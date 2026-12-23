import hashlib
import io
import zipfile

import pytest

from cellseg import download_data
from cellseg.download_data import BASE_URL, unpack, verify


class FakeResponse(io.BytesIO):
    def __init__(self, content: bytes, url: str):
        super().__init__(content)
        self.url = url


@pytest.fixture
def fake_host(monkeypatch):
    """Replace the network by one small archive, and return a function that sets the answer."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("images/a.tif", "a")
    good = buffer.getvalue()
    monkeypatch.setattr(download_data, "SHA256", {"a.zip": hashlib.sha256(good).hexdigest()})

    def serve(content: bytes = good, final_url: str | None = None) -> None:
        monkeypatch.setattr(
            download_data.urllib.request,
            "urlopen",
            lambda url, timeout: FakeResponse(content, final_url or url),
        )

    return serve


def test_download_verifies_and_unpacks(tmp_path, fake_host):
    fake_host()
    download_data.main(["--data-dir", str(tmp_path)])
    assert (tmp_path / "BBBC039" / "images" / "a.tif").read_text() == "a"
    download_data.main(["--data-dir", str(tmp_path), "--verify-only"])


def test_wrong_download_is_refused_and_does_not_block_the_next_attempt(tmp_path, fake_host):
    fake_host(content=b"cut off")
    with pytest.raises(SystemExit, match="Refused"):
        download_data.main(["--data-dir", str(tmp_path)])
    assert not (tmp_path / "BBBC039").exists()
    assert not (tmp_path / "archives" / "a.zip").exists()
    fake_host()
    download_data.main(["--data-dir", str(tmp_path)])
    assert (tmp_path / "BBBC039" / "images" / "a.tif").exists()


@pytest.mark.parametrize(
    "final_url", ["https://example.org/a.zip", BASE_URL.replace("https", "http") + "a.zip"]
)
def test_redirect_away_from_the_official_host_is_refused(tmp_path, fake_host, final_url):
    fake_host(final_url=final_url)
    with pytest.raises(SystemExit, match="redirects"):
        download_data.main(["--data-dir", str(tmp_path)])
    assert not (tmp_path / "BBBC039").exists()


def test_archive_with_another_hash_is_refused(tmp_path):
    archive = tmp_path / "images.zip"
    archive.write_bytes(b"not the data set")
    with pytest.raises(SystemExit, match="Refused"):
        verify(archive, "0" * 64)


@pytest.mark.parametrize("unsafe", ["../outside.txt", "/outside.txt"])
def test_member_outside_the_target_is_refused(tmp_path, unsafe):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("inside.txt", "a")
        zip_file.writestr(unsafe, "b")
    with pytest.raises(SystemExit, match="unsafe path"):
        unpack(archive, tmp_path / "target")
    assert not (tmp_path / "target").exists()


def test_unpack_skips_macos_resource_files(tmp_path):
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("images/a.tif", "a")
        zip_file.writestr("__MACOSX/images/._a.tif", "b")
    unpack(archive, tmp_path / "target")
    files = [path.name for path in (tmp_path / "target").rglob("*") if path.is_file()]
    assert files == ["a.tif"]
