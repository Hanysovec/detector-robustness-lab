import json
import time
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.progress import Progress

from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import file_sha256

MIRROR = "http://dl.yf.io/bdd100k"
VAL_MEMBER = "100k/val"
IMAGE_SIZE = (1280, 720)
COCO_CATEGORY_IDS = {
    "person": 1,
    "rider": 1,
    "car": 3,
    "truck": 8,
    "bus": 6,
    "bike": 2,
    "traffic light": 10,
}
GROUPS = {
    "clear_day": ("daytime", "clear"),
    "night": ("night", "clear"),
    "rain": ("daytime", "rainy"),
    "snow": ("daytime", "snowy"),
}
REFERENCE = "clear_day"
CITY = "city street"

_TIMEOUT_SECONDS = 60
_CHUNK_BYTES = 1024 * 1024
_ATTEMPTS = 6
_FIRST_WAIT_SECONDS = 2


@dataclass(frozen=True, slots=True)
class Archive:
    name: str
    size: int
    sha256: str


LABELS = Archive(
    "bdd100k_labels.zip",
    189_638_612,
    "7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a",
)
IMAGES = Archive(
    "bdd100k_images_100k.zip",
    5_669_071_832,
    "afd149eadb49657ef5ad7bb6e9d77cc8b7927a576ee2b475b720028274e02784",
)


@dataclass(frozen=True, slots=True)
class Frame:
    name: str
    time_of_day: str
    weather: str
    scene: str
    boxes: tuple[tuple[int, float, float, float, float], ...]

    @property
    def group(self) -> str | None:
        for group, (time_of_day, weather) in GROUPS.items():
            if (self.time_of_day, self.weather) == (time_of_day, weather):
                return group
        return None


def ensure_archive(archive: Archive, directory: Path) -> Path:
    target = directory / archive.name
    if target.is_file() and target.stat().st_size == archive.size:
        _verify(archive, target)
        return target
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.partial")
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            _resume(f"{MIRROR}/{archive.name}", partial, archive.size)
            break
        except OSError:
            if attempt == _ATTEMPTS:
                raise
            time.sleep(_FIRST_WAIT_SECONDS * 2 ** (attempt - 1))
    _verify(archive, partial)
    partial.replace(target)
    return target


def _resume(url: str, partial: Path, size: int) -> None:
    done = partial.stat().st_size if partial.is_file() else 0
    if done >= size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    with (
        urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response,
        partial.open("ab") as output,
        Progress() as progress,
    ):
        task = progress.add_task(url.rsplit("/", 1)[-1], total=size, completed=done)
        while chunk := response.read(_CHUNK_BYTES):
            output.write(chunk)
            progress.advance(task, len(chunk))
    if partial.stat().st_size != size:
        raise OSError(f"{url} ended after {partial.stat().st_size} of {size} bytes")


def _verify(archive: Archive, path: Path) -> None:
    if file_sha256(path) != archive.sha256:
        raise DatasetError(
            f"{path} does not match the expected checksum. Move it away and run the command again."
        )


def extract_images(archive: Path, names: Iterable[str], directory: Path) -> None:
    wanted = {f"{VAL_MEMBER}/{name}.jpg" for name in names}
    missing = [m for m in sorted(wanted) if not (directory / Path(m).name).is_file()]
    if not missing:
        return
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        available = set(source.namelist())
        absent = [m for m in missing if m not in available]
        if absent:
            raise DatasetError(f"{archive} lacks {len(absent)} images, for example {absent[0]}")
        for member in missing:
            target = directory / Path(member).name
            partial = target.with_name(f"{target.name}.partial")
            partial.write_bytes(source.read(member))
            partial.replace(target)


def read_frames(archive: Path) -> list[Frame]:
    with zipfile.ZipFile(archive) as source:
        members = sorted(
            n for n in source.namelist() if n.startswith(f"{VAL_MEMBER}/") and n.endswith(".json")
        )
        if not members:
            raise DatasetError(f"{archive} contains no labels in {VAL_MEMBER}")
        return [parse_frame(json.loads(source.read(member))) for member in members]


def parse_frame(content: Mapping[str, Any]) -> Frame:
    attributes = content["attributes"]
    boxes = []
    for frame in content["frames"]:
        for item in frame["objects"]:
            category = COCO_CATEGORY_IDS.get(item["category"])
            if category is None or "box2d" not in item:
                continue
            box = item["box2d"]
            boxes.append(
                (
                    category,
                    float(box["x1"]),
                    float(box["y1"]),
                    float(box["x2"] - box["x1"]),
                    float(box["y2"] - box["y1"]),
                )
            )
    return Frame(
        name=content["name"],
        time_of_day=attributes["timeofday"],
        weather=attributes["weather"],
        scene=attributes["scene"],
        boxes=tuple(boxes),
    )


def image_ids(frames: Iterable[Frame]) -> dict[str, int]:
    return {name: index for index, name in enumerate(sorted(f.name for f in frames), start=1)}


def select(frames: Iterable[Frame], group: str, scene: str | None = None) -> list[Frame]:
    return [f for f in frames if f.group == group and (scene is None or f.scene == scene)]


def to_coco(frames: Iterable[Frame], ids: Mapping[str, int]) -> dict[str, Any]:
    width, height = IMAGE_SIZE
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for frame in sorted(frames, key=lambda f: ids[f.name]):
        images.append({"id": ids[frame.name], "width": width, "height": height})
        for category, x, y, box_width, box_height in frame.boxes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": ids[frame.name],
                    "category_id": category,
                    "bbox": [x, y, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                }
            )
    categories = sorted(set(COCO_CATEGORY_IDS.values()))
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c} for c in categories],
    }
