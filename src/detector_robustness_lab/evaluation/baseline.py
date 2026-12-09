import math
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from detector_robustness_lab.datasets.coco import CocoImage, load_images
from detector_robustness_lab.datasets.download import ANNOTATIONS_PATH, IMAGES_PATH
from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.hashing import file_sha256
from detector_robustness_lab.datasets.subset import SubsetManifest
from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator, CocoMetrics
from detector_robustness_lab.evaluation.inference import detect_images
from detector_robustness_lab.types import Detector

VAL2017_SIZE = 5000
FULL_SET_TOLERANCE = 0.005
SAMPLING_TOLERANCE = 1.5


class PublishedComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    measured: float
    published: float
    tolerance: float

    @property
    def deviation(self) -> float:
        return self.measured - self.published

    @property
    def within_tolerance(self) -> bool:
        return abs(self.deviation) <= self.tolerance


def map_tolerance(image_count: int) -> float:
    sampling = math.sqrt(max(0.0, 1 / image_count - 1 / VAL2017_SIZE))
    return FULL_SET_TOLERANCE + SAMPLING_TOLERANCE * sampling


def compare_with_published(
    measured: float, published: float, image_count: int
) -> PublishedComparison:
    return PublishedComparison(
        measured=measured, published=published, tolerance=map_tolerance(image_count)
    )


def select_images(data_dir: Path, manifest: SubsetManifest | None) -> list[CocoImage]:
    annotations = data_dir / ANNOTATIONS_PATH
    images = load_images(annotations)
    if manifest is None:
        return images
    if file_sha256(annotations) != manifest.annotations_sha256:
        raise DatasetError(f"{annotations} is not the file the subset manifest was created from")
    selected = set(manifest.image_ids)
    return [image for image in images if image.id in selected]


def evaluate_baseline(
    detector: Detector, data_dir: Path, images: Sequence[CocoImage]
) -> CocoMetrics:
    evaluator = CocoEvaluator(data_dir / ANNOTATIONS_PATH)
    detections = detect_images(detector, images, data_dir / IMAGES_PATH, detector.info.name)
    return evaluator.evaluate(detections)
