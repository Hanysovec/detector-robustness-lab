import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from rich.progress import track

from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import file_sha256

REVISION = "443fa606fe484fca8fa8e4438d9de5bed011cfcf"
EXPOSURE_RATIOS = (10, 20, 30, 40, 50, 100)
NORMAL_IMAGES = Path("RGB_Normal/JPEGImages")
DARK_IMAGES = Path("RGB_Dark/JPEGImages")
ANNOTATIONS = Path("annotations/lis_coco_png_traintest.json")
COCO_CATEGORY_IDS = {0: 2, 1: 3, 2: 4, 3: 6, 4: 44, 5: 62, 6: 67, 7: 72}

_REPOSITORY = "https://huggingface.co"
_DATASET = "datasets/Linwei-Chen/LIS"
_TIMEOUT_SECONDS = 60
_DOWNLOAD_THREADS = 4
_ATTEMPTS = 6
_FIRST_WAIT_SECONDS = 2


@dataclass(frozen=True, slots=True)
class RemoteFile:
    path: str
    sha256: str


def ratio_annotations(ratio: int) -> Path:
    return Path(f"annotations/lis_coco_png_{ratio}x.json")


def download(directory: Path) -> None:
    annotations = {str(ANNOTATIONS), *(str(ratio_annotations(r)) for r in EXPOSURE_RATIOS)}
    files = [file for file in _list_files("annotations") if file.path in annotations]
    for folder in (NORMAL_IMAGES, DARK_IMAGES):
        files += _list_files(folder.as_posix())
    with ThreadPoolExecutor(_DOWNLOAD_THREADS) as pool:
        for _ in track(
            pool.map(partial(_ensure_file, directory=directory), files),
            description="LIS",
            total=len(files),
        ):
            pass


def _list_files(folder: str) -> list[RemoteFile]:
    files = []
    url: str | None = f"{_REPOSITORY}/api/{_DATASET}/tree/{REVISION}/{folder}?limit=1000"
    while url:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
            entries = json.load(response)
            link = response.headers.get("Link", "")
        files += [RemoteFile(e["path"], e["lfs"]["oid"]) for e in entries if "lfs" in e]
        url = link.split(">")[0].removeprefix("<") if 'rel="next"' in link else None
    return files


def _ensure_file(file: RemoteFile, directory: Path) -> None:
    target = directory / file.path
    if target.is_file() and file_sha256(target) == file.sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target.with_name(f"{target.name}.partial")
    url = f"{_REPOSITORY}/{_DATASET}/resolve/{REVISION}/{urllib.parse.quote(file.path)}"
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
                partial_path.write_bytes(response.read())
            break
        except OSError:
            if attempt == _ATTEMPTS:
                raise
            time.sleep(_FIRST_WAIT_SECONDS * 2 ** (attempt - 1))
    if file_sha256(partial_path) != file.sha256:
        raise DatasetError(f"{url} does not match the expected checksum")
    partial_path.replace(target)
