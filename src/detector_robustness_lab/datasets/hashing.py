import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = (p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
    for file in sorted(files, key=lambda p: p.name):
        digest.update(f"{file_sha256(file)}  {file.name}\n".encode())
    return digest.hexdigest()


def content_sha256(path: Path) -> str:
    return directory_sha256(path) if path.is_dir() else file_sha256(path)
