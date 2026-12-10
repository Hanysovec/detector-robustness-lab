from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rich.progress import track

from detector_robustness_lab.datasets.coco import CocoImage
from detector_robustness_lab.datasets.images import load_rgb
from detector_robustness_lab.types import Detections, Detector

ImageTransform = Callable[[NDArray[np.uint8], int], NDArray[np.uint8]]


def detect_images(
    detector: Detector,
    images: Sequence[CocoImage],
    images_dir: Path,
    description: str,
    transform: ImageTransform | None = None,
) -> dict[int, Detections]:
    detections = {}
    for image in track(images, description=description):
        pixels = load_rgb(images_dir / image.file_name)
        if transform is not None:
            pixels = transform(pixels, image.id)
        detections[image.id] = detector.predict([pixels])[0]
    return detections
