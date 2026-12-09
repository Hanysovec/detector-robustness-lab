from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from detector_robustness_lab.datasets.errors import DatasetError


class CocoImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    file_name: str


class _AnnotationFile(BaseModel):
    images: list[CocoImage]


def load_images(annotations_path: Path) -> list[CocoImage]:
    try:
        return _AnnotationFile.model_validate_json(annotations_path.read_bytes()).images
    except ValidationError as error:
        raise DatasetError(f"{annotations_path} is not a COCO annotation file: {error}") from error
