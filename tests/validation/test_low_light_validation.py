import json
from pathlib import Path

import numpy as np
import pytest

from detector_robustness_lab.corruptions.photometric import underexpose
from detector_robustness_lab.datasets.categories import COCO_CATEGORIES
from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator
from detector_robustness_lab.types import Detections
from detector_robustness_lab.validation import lis
from detector_robustness_lab.validation.low_light import (
    ResamplingEvaluator,
    measure_ratio,
    summarise,
    to_coco,
)

CONTENT = {
    "images": [{"id": i, "width": 1200, "height": 800} for i in (1, 3, 5, 7)],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 600, 400]},
        {"id": 2, "image_id": 3, "category_id": 1, "bbox": [300, 200, 300, 200]},
        {"id": 3, "image_id": 5, "category_id": 5, "bbox": [0, 400, 1200, 400]},
        {"id": 4, "image_id": 7, "category_id": 5, "bbox": [120, 80, 240, 160]},
    ],
}


@pytest.fixture
def annotations(tmp_path: Path) -> Path:
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(to_coco(CONTENT, (600, 400))))
    return path


def _detections(offset: float, skipped: tuple[int, ...] = ()) -> dict[int, Detections]:
    content = to_coco(CONTENT, (600, 400))
    found = {}
    for annotation in content["annotations"]:
        x, y, width, height = annotation["bbox"]
        boxes = [[x + offset, y, x + offset + width, y + height], [0, 0, 5, 5]]
        count = 0 if annotation["image_id"] in skipped else 2
        found[annotation["image_id"]] = Detections(
            boxes_xyxy=np.array(boxes, dtype=np.float32)[:count],
            scores=np.array([0.9, 0.95], dtype=np.float32)[:count],
            category_ids=np.array([annotation["category_id"]] * 2, dtype=np.int64)[:count],
        )
    return found


def test_categories_follow_the_true_meaning_of_the_lis_ids() -> None:
    names = [COCO_CATEGORIES[i] for i in lis.COCO_CATEGORY_IDS.values()]

    assert list(lis.COCO_CATEGORY_IDS) == list(range(8))
    assert names == ["bicycle", "car", "motorcycle", "bus", "bottle", "chair", "dining table", "tv"]


def test_boxes_are_scaled_with_the_image() -> None:
    converted = to_coco(CONTENT, (600, 400))

    assert converted["annotations"][1]["bbox"] == [150, 100, 150, 100]
    assert converted["annotations"][1]["area"] == 15000
    assert converted["annotations"][1]["category_id"] == 3


@pytest.mark.parametrize("offset", [0.0, 12.0, 40.0])
def test_map_of_all_images_matches_the_coco_evaluator(annotations: Path, offset: float) -> None:
    detections = _detections(offset, skipped=(7,))

    result = ResamplingEvaluator(annotations, detections).mean_average_precision(np.arange(4))

    assert result == pytest.approx(CocoEvaluator(annotations).evaluate(detections).map)


def test_map_of_a_selection_matches_the_coco_evaluator(annotations: Path) -> None:
    detections = _detections(12.0, skipped=(7,))
    evaluator = ResamplingEvaluator(annotations, detections)
    selected = {i: detections[i] for i in (1, 5)}

    result = evaluator.mean_average_precision(np.array([0, 2]))

    assert result == pytest.approx(CocoEvaluator(annotations).evaluate(selected).map)
    assert evaluator.mean_average_precision(np.array([3, 3])) == 0


@pytest.mark.parametrize("ratio", [10, 40])
def test_measured_ratio_recovers_a_known_exposure_loss(ratio: int) -> None:
    normal = np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8)

    dark = underexpose(normal, float(np.log2(ratio)))

    assert measure_ratio(normal, dark, 1) == pytest.approx(ratio, rel=0.05)
    assert measure_ratio(normal, np.zeros_like(normal), 30) == 30


def test_summary_compares_conditions_with_the_real_images(
    annotations: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("detector_robustness_lab.validation.low_light.BOOTSTRAP_SAMPLES", 5)
    monkeypatch.setattr(lis, "EXPOSURE_RATIOS", (10, 20))
    perfect = ResamplingEvaluator(annotations, _detections(0.0))
    shifted = ResamplingEvaluator(annotations, _detections(12.0))
    evaluators = {"normal": perfect, "real_dark": shifted, "noise": shifted, "exposure": perfect}

    result = summarise(evaluators, {1: 10, 3: 10, 5: 20, 7: 20})

    assert result["difference_to_real"]["noise"] == 0
    assert result["difference_to_real_interval"]["noise"] == [0, 0]
    assert result["difference_to_real"]["exposure"] > 0
    assert result["by_ratio"]["10"]["images"] == 2
