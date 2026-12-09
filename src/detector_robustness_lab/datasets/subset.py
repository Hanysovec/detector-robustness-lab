import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError, model_validator

from detector_robustness_lab.datasets.coco import load_images
from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import file_sha256


class SubsetManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: Literal["coco-val2017"] = "coco-val2017"
    selection: Literal["sha256(seed:image_id)"] = "sha256(seed:image_id)"
    seed: int
    size: PositiveInt
    annotations_sha256: str
    image_ids: tuple[int, ...]

    @model_validator(mode="after")
    def _check_image_ids(self) -> Self:
        if len(self.image_ids) != self.size:
            raise ValueError(f"expected {self.size} image IDs, found {len(self.image_ids)}")
        if len(set(self.image_ids)) != self.size:
            raise ValueError("image IDs are not unique")
        return self


def select_image_ids(image_ids: Iterable[int], size: int, seed: int) -> tuple[int, ...]:
    available = set(image_ids)
    if not 1 <= size <= len(available):
        raise DatasetError(f"subset size must be between 1 and {len(available)}, got {size}")

    def rank(image_id: int) -> str:
        return hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()

    return tuple(sorted(sorted(available, key=rank)[:size]))


def build_manifest(annotations_path: Path, size: int, seed: int) -> SubsetManifest:
    images = load_images(annotations_path)
    return SubsetManifest(
        seed=seed,
        size=size,
        annotations_sha256=file_sha256(annotations_path),
        image_ids=select_image_ids((image.id for image in images), size, seed),
    )


def read_manifest(path: Path) -> SubsetManifest:
    try:
        return SubsetManifest.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise DatasetError(f"{path} is not a valid subset manifest: {error}") from error


def write_manifest(manifest: SubsetManifest, path: Path) -> bool:
    if path.exists():
        if read_manifest(path) == manifest:
            return False
        raise DatasetError(f"{path} already exists with different content")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return True
