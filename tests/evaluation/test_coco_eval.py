import json
from pathlib import Path

import numpy as np
import pytest

from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator
from detector_robustness_lab.types import Detections

Box = tuple[float, float, float, float]

IMAGES = (1, 2, 3)
OBJECTS: dict[int, Box] = {1: (10, 10, 60, 60), 2: (20, 30, 90, 80)}


def _detections(box: Box | None, category_id: int = 1) -> Detections:
    boxes = [] if box is None else [box]
    return Detections(
        boxes_xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.full(len(boxes), 0.9, dtype=np.float32),
        category_ids=np.full(len(boxes), category_id, dtype=np.int64),
    )


@pytest.fixture
def evaluator(tmp_path: Path) -> CocoEvaluator:
    annotations = [
        {
            "id": image_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "area": (x2 - x1) * (y2 - y1),
            "iscrowd": 0,
        }
        for image_id, (x1, y1, x2, y2) in OBJECTS.items()
    ]
    path = tmp_path / "instances.json"
    path.write_text(
        json.dumps(
            {
                "images": [{"id": i, "file_name": f"{i}.jpg"} for i in IMAGES],
                "annotations": annotations,
                "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}],
            }
        )
    )
    return CocoEvaluator(path)


def test_perfect_detections_score_one(evaluator: CocoEvaluator) -> None:
    metrics = evaluator.evaluate({i: _detections(OBJECTS.get(i)) for i in IMAGES})

    assert metrics.map == pytest.approx(1.0)
    assert metrics.map_medium == pytest.approx(1.0)
    assert metrics.map_small is None


def test_missed_object_lowers_the_score(evaluator: CocoEvaluator) -> None:
    metrics = evaluator.evaluate({1: _detections(OBJECTS[1]), 2: _detections(None)})

    assert metrics.map == pytest.approx(51 / 101)


def test_only_evaluated_images_count(evaluator: CocoEvaluator) -> None:
    metrics = evaluator.evaluate({1: _detections(OBJECTS[1])})

    assert metrics.map == pytest.approx(1.0)


def test_wrong_category_scores_zero(evaluator: CocoEvaluator) -> None:
    metrics = evaluator.evaluate({1: _detections(OBJECTS[1], category_id=2)})

    assert metrics.map == 0.0


def test_no_detections_score_zero(evaluator: CocoEvaluator) -> None:
    metrics = evaluator.evaluate({i: _detections(None) for i in IMAGES})

    assert metrics.map == 0.0


def test_images_without_objects_are_rejected(evaluator: CocoEvaluator) -> None:
    with pytest.raises(ValueError, match="no annotated objects"):
        evaluator.evaluate({3: _detections(None)})


def test_evaluation_prints_nothing(
    evaluator: CocoEvaluator, capsys: pytest.CaptureFixture[str]
) -> None:
    evaluator.evaluate({1: _detections(OBJECTS[1])})

    assert capsys.readouterr().out == ""
