from pathlib import Path

import numpy as np

from detector_robustness_lab.robustness.cache import load_detections, save_detections
from detector_robustness_lab.types import Detections


def _detections(count: int) -> Detections:
    return Detections(
        boxes_xyxy=np.arange(count * 4, dtype=np.float32).reshape(count, 4),
        scores=np.linspace(0, 1, count, dtype=np.float32),
        category_ids=np.arange(count, dtype=np.int64),
    )


def test_round_trip_keeps_images_without_detections(tmp_path: Path) -> None:
    path = tmp_path / "predictions" / "clean.npz"
    original = {7: _detections(2), 3: _detections(0), 9: _detections(3)}

    save_detections(original, path)
    loaded = load_detections(path, [7, 3, 9])

    assert loaded is not None
    assert list(loaded) == [7, 3, 9]
    for image_id, expected in original.items():
        np.testing.assert_array_equal(loaded[image_id].boxes_xyxy, expected.boxes_xyxy)
        np.testing.assert_array_equal(loaded[image_id].scores, expected.scores)
        np.testing.assert_array_equal(loaded[image_id].category_ids, expected.category_ids)
    assert [p.name for p in path.parent.iterdir()] == ["clean.npz"]


def test_cache_for_other_images_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "clean.npz"
    save_detections({1: _detections(1)}, path)

    assert load_detections(path, [1, 2]) is None
    assert load_detections(tmp_path / "missing.npz", [1]) is None
