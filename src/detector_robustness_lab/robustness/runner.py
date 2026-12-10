import hashlib
import json
import platform
import re
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import features

from detector_robustness_lab import __version__
from detector_robustness_lab.config import RunConfig
from detector_robustness_lab.corruptions.suite import corrupt
from detector_robustness_lab.datasets.coco import CocoImage
from detector_robustness_lab.datasets.download import ANNOTATIONS_PATH, IMAGES_PATH
from detector_robustness_lab.datasets.hashing import file_sha256
from detector_robustness_lab.datasets.subset import SubsetManifest
from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator, CocoMetrics
from detector_robustness_lab.evaluation.inference import ImageTransform, detect_images
from detector_robustness_lab.robustness.cache import load_detections, save_detections
from detector_robustness_lab.robustness.results import (
    ConditionResult,
    DatasetInfo,
    RobustnessResult,
)
from detector_robustness_lab.robustness.score import ScoreError
from detector_robustness_lab.types import Detector, DetectorInfo


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{name: version(name) for name in ("numpy", "pillow", "pycocotools", "scipy")},
        "libjpeg": str(features.version("jpg")),
    }


def run_directory(
    output_dir: Path,
    detector: DetectorInfo,
    dataset: DatasetInfo,
    images: Sequence[CocoImage],
    seed: int,
) -> Path:
    identity = {
        "tool_version": __version__,
        "detector": asdict(detector),
        "dataset": dataset.model_dump(),
        "image_ids": [image.id for image in images],
        "seed": seed,
        "libraries": library_versions(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    name = re.sub(r"[^A-Za-z0-9.]+", "_", detector.name).strip("_")
    return output_dir / f"{name}_{digest[:12]}"


def run_robustness(
    detector: Detector,
    config: RunConfig,
    images: Sequence[CocoImage],
    manifest: SubsetManifest | None,
    fresh: bool = False,
) -> tuple[RobustnessResult, Path]:
    annotations = config.data_dir / ANNOTATIONS_PATH
    dataset = DatasetInfo(
        name="coco-val2017",
        image_count=len(images),
        annotations_sha256=file_sha256(annotations),
        subset_seed=manifest.seed if manifest else None,
    )
    directory = run_directory(config.output_dir, detector.info, dataset, images, config.seed)
    evaluator = CocoEvaluator(annotations)
    image_ids = [image.id for image in images]

    def evaluate(label: str, transform: ImageTransform | None = None) -> CocoMetrics:
        cache = directory / "predictions" / f"{label}.npz"
        detections = None if fresh else load_detections(cache, image_ids)
        if detections is None:
            detections = detect_images(
                detector, images, config.data_dir / IMAGES_PATH, label, transform
            )
            save_detections(detections, cache)
        return evaluator.evaluate(detections)

    clean = evaluate("clean")
    if clean.map <= 0:
        raise ScoreError(
            "the clean mAP is 0, so there is nothing to compare corrupted images with; "
            "check the detector with the baseline command"
        )
    conditions = tuple(
        ConditionResult(
            corruption=name,
            severity=severity,
            metrics=evaluate(
                f"{name}_{severity}",
                partial(_corrupt_image, name=name, severity=severity, seed=config.seed),
            ),
        )
        for name in config.corruptions
        for severity in config.severities
    )
    result = RobustnessResult(
        tool_version=__version__,
        created_at=datetime.now(UTC),
        detector=detector.info,
        dataset=dataset,
        corruption_seed=config.seed,
        library_versions=library_versions(),
        clean=clean,
        conditions=conditions,
    )
    return result, directory


def _corrupt_image(
    image: NDArray[np.uint8], image_id: int, name: str, severity: int, seed: int
) -> NDArray[np.uint8]:
    return corrupt(image, name, severity, seed=seed, image_id=image_id)
