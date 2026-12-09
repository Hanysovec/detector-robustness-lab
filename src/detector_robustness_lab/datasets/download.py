import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from rich.progress import wrap_file

from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import content_sha256, file_sha256

ANNOTATIONS_PATH = Path("annotations/instances_val2017.json")
IMAGES_PATH = Path("val2017")

_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org"
_TIMEOUT_SECONDS = 60
_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Asset:
    url: str
    archive_sha256: str
    path: Path
    content_sha256: str


COCO_VAL2017 = (
    Asset(
        url=f"{_BASE_URL}/annotations/annotations_trainval2017.zip",
        archive_sha256="113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        path=ANNOTATIONS_PATH,
        content_sha256="e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    ),
    Asset(
        url=f"{_BASE_URL}/zips/val2017.zip",
        archive_sha256="4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        path=IMAGES_PATH,
        content_sha256="a5adfa59f2bf29d9acc5bdd8b7b189a4c997916945457436c557ec3a7826ff7d",
    ),
)


def ensure_asset(asset: Asset, data_dir: Path) -> bool:
    target = data_dir / asset.path
    if target.exists():
        if content_sha256(target) != asset.content_sha256:
            raise DatasetError(
                f"{target} exists but does not match the expected checksum. "
                "Move it away and run the command again."
            )
        return False

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix=".download-") as staging:
        staging_dir = Path(staging)
        archive = staging_dir / "archive.zip"
        _download(asset.url, archive)
        if file_sha256(archive) != asset.archive_sha256:
            raise DatasetError(f"{asset.url} does not match the expected checksum")
        extracted = _extract(archive, asset.path, staging_dir / "extracted")
        if content_sha256(extracted) != asset.content_sha256:
            raise DatasetError(f"{asset.path} from {asset.url} has unexpected content")
        target.parent.mkdir(parents=True, exist_ok=True)
        extracted.rename(target)
    return True


def _download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
        total = int(response.headers.get("Content-Length", 0))
        with (
            wrap_file(response, total=total, description=url.rsplit("/", 1)[-1]) as source,
            destination.open("wb") as output,
        ):
            while chunk := source.read(_CHUNK_BYTES):
                output.write(chunk)


def _extract(archive: Path, member: Path, destination: Path) -> Path:
    prefix = member.as_posix()
    with zipfile.ZipFile(archive) as source:
        names = [n for n in source.namelist() if n == prefix or n.startswith(f"{prefix}/")]
        if not names:
            raise DatasetError(f"{prefix} is missing from the downloaded archive")
        source.extractall(destination, members=names)
    return destination / member
