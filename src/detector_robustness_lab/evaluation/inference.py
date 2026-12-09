from collections.abc import Sequence
from pathlib import Path

from rich.progress import track

from detector_robustness_lab.datasets.coco import CocoImage
from detector_robustness_lab.datasets.images import load_rgb
from detector_robustness_lab.types import Detections, Detector


def detect_images(
    detector: Detector, images: Sequence[CocoImage], images_dir: Path, description: str
) -> dict[int, Detections]:
    return {
        image.id: detector.predict([load_rgb(images_dir / image.file_name)])[0]
        for image in track(images, description=description)
    }
