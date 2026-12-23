"""Download BBBC039 from the Broad Institute, verify the archives and unpack them."""

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://data.broadinstitute.org/bbbc/BBBC039/"
SHA256 = {
    "images.zip": "6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7",
    "masks.zip": "f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710",
    "metadata.zip": "a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2",
}
TIMEOUT_SECONDS = 60


def download(url: str, path: Path, expected_sha256: str) -> None:
    """Write to a .part file and rename it only after the hash check.

    A broken or wrong download therefore never blocks the next attempt.
    """
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        if not response.url.startswith(BASE_URL):
            raise SystemExit(f"Refused: {url} redirects to {response.url}")
        with open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
    verify(partial, expected_sha256)
    partial.replace(path)


def verify(path: Path, expected_sha256: str) -> None:
    with open(path, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    print(f"{path.name}  sha256 {actual}")
    if actual != expected_sha256:
        raise SystemExit(f"Refused: {path} does not have the pinned SHA-256 {expected_sha256}")


def unpack(archive: Path, target: Path) -> None:
    """Unpack all members, after checking that none of them leaves the target folder."""
    root = target.resolve()
    with zipfile.ZipFile(archive) as zip_file:
        names = zip_file.namelist()
        for name in names:
            if not (root / name).resolve().is_relative_to(root):
                raise SystemExit(f"Refused: {archive} contains the unsafe path {name}")
        # The archives also hold macOS resource files that are not images.
        zip_file.extractall(root, [name for name in names if not name.startswith("__MACOSX")])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="check the archives on disk; do not download or unpack",
    )
    args = parser.parse_args(argv)

    archives = args.data_dir / "archives"
    if not args.verify_only:
        archives.mkdir(parents=True, exist_ok=True)
    for name, expected_sha256 in SHA256.items():
        archive = archives / name
        if archive.exists():
            verify(archive, expected_sha256)
        elif args.verify_only:
            raise SystemExit(f"Missing archive: {archive}")
        else:
            print(f"Downloading {BASE_URL + name}")
            download(BASE_URL + name, archive, expected_sha256)
        if not args.verify_only:
            unpack(archive, args.data_dir / "BBBC039")
    print("All archives match the pinned hashes.")


if __name__ == "__main__":
    main()
