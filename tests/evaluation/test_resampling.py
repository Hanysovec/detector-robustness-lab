import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator
from detector_robustness_lab.evaluation.resampling import resampling_weights
from detector_robustness_lab.types import Detections

IMAGES = 12
CATEGORIES = (1, 2, 3)


def _boxes(rng: np.random.Generator, count: int) -> NDArray[np.float64]:
    corners = rng.integers(0, 60, (count, 2))
    return np.hstack([corners, corners + rng.integers(10, 40, (count, 2))]).astype(np.float64)


def _write(
    path: Path, truth: dict[int, tuple[NDArray[np.float64], NDArray[np.int64], bool]]
) -> None:
    annotations = [
        {
            "image_id": image_id,
            "category_id": int(category),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "area": (x2 - x1) * (y2 - y1),
            "iscrowd": int(crowd and index == 0),
        }
        for image_id, (boxes, categories, crowd) in truth.items()
        for index, ((x1, y1, x2, y2), category) in enumerate(
            zip(boxes.tolist(), categories, strict=True)
        )
    ]
    content = {
        "images": [{"id": i} for i in truth],
        "annotations": [{"id": i, **a} for i, a in enumerate(annotations, start=1)],
        "categories": [{"id": i} for i in CATEGORIES],
    }
    path.write_text(json.dumps(content))


def _scene(
    path: Path, seed: int, copies: NDArray[np.int64]
) -> tuple[CocoEvaluator, dict[int, Detections]]:
    rng = np.random.default_rng(seed)
    truth = {}
    detections = {}
    next_id = 1
    for image in range(IMAGES):
        boxes = _boxes(rng, 4 if image % 5 else 0)
        categories = rng.choice(CATEGORIES[:2], len(boxes))
        noisy = np.repeat(boxes, 2, axis=0) + rng.integers(-6, 7, (2 * len(boxes), 4))
        found = np.vstack([noisy, _boxes(rng, 3)]).astype(np.float32)
        labels = np.concatenate([np.repeat(categories, 2), rng.choice(CATEGORIES, 3)])
        scores = rng.random(len(found)).astype(np.float32)
        for _ in range(copies[image]):
            truth[next_id] = (boxes, categories, image % 4 == 3)
            detections[next_id] = Detections(found, scores, labels.astype(np.int64))
            next_id += 1
    _write(path, truth)
    return CocoEvaluator(path), detections


@pytest.mark.parametrize("seed", range(8))
def test_weighted_map_equals_pycocotools_on_repeated_images(tmp_path: Path, seed: int) -> None:
    weights = resampling_weights(IMAGES, 3, seed)
    original, detections = _scene(tmp_path / "original.json", seed, np.ones(IMAGES, dtype=np.int64))

    _, samples = original.evaluate_resampled(detections, weights)

    for index, copies in enumerate(weights):
        repeated, repeated_detections = _scene(tmp_path / f"{index}.json", seed, copies)
        expected = repeated.evaluate(repeated_detections).map
        assert samples[index] == pytest.approx(expected, abs=1e-12)


def test_unit_weights_give_the_ordinary_map(tmp_path: Path) -> None:
    ones = np.ones((1, IMAGES), dtype=np.int64)
    evaluator, detections = _scene(tmp_path / "truth.json", 0, ones[0])

    metrics, samples = evaluator.evaluate_resampled(detections, ones)

    assert metrics == evaluator.evaluate(detections)
    assert 0 < metrics.map < 1
    assert samples[0] == pytest.approx(metrics.map, abs=1e-12)


def test_no_detections_give_zero(tmp_path: Path) -> None:
    ones = np.ones((1, IMAGES), dtype=np.int64)
    evaluator, detections = _scene(tmp_path / "truth.json", 0, ones[0])
    nothing = Detections(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros(0, dtype=np.float32),
        np.zeros(0, dtype=np.int64),
    )

    _, samples = evaluator.evaluate_resampled(dict.fromkeys(detections, nothing), ones)

    assert samples.tolist() == [0.0]


def test_map_is_undefined_without_objects(tmp_path: Path) -> None:
    evaluator, detections = _scene(tmp_path / "truth.json", 0, np.ones(IMAGES, dtype=np.int64))
    only_empty_images = np.array([[image % 5 == 0 for image in range(IMAGES)]], dtype=np.int64)

    _, samples = evaluator.evaluate_resampled(detections, only_empty_images)

    assert np.isnan(samples).all()


def test_weights_resample_all_images_reproducibly() -> None:
    weights = resampling_weights(50, 20, 3)

    assert weights.shape == (20, 50)
    assert set(weights.sum(axis=1).tolist()) == {50}
    assert np.array_equal(weights, resampling_weights(50, 20, 3))
    assert not np.array_equal(weights, resampling_weights(50, 20, 4))


def test_weights_follow_the_sorted_image_ids(tmp_path: Path) -> None:
    evaluator, detections = _scene(tmp_path / "truth.json", 0, np.ones(IMAGES, dtype=np.int64))
    weights = resampling_weights(IMAGES, 3, 0)
    reordered = dict(reversed(detections.items()))

    _, samples = evaluator.evaluate_resampled(reordered, weights)

    assert samples.tolist() == evaluator.evaluate_resampled(detections, weights)[1].tolist()
    selected = np.array([[1, 1, *[0] * (IMAGES - 2)]], dtype=np.int64)
    only_first = {i: detections[i] for i in (1, 2)}
    _, samples = evaluator.evaluate_resampled(reordered, selected)
    assert samples[0] == pytest.approx(evaluator.evaluate(only_first).map, abs=1e-12)
