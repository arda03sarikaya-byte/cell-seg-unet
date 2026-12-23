import zipfile

import pytest

from cellseg.download_data import unpack, verify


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
