from types import SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from detector_robustness_lab.adapters.ultralytics import UltralyticsDetector
from detector_robustness_lab.datasets.categories import COCO_CATEGORIES
from detector_robustness_lab.types import DetectorError, DetectorInfo

INFO = DetectorInfo(
    name="ultralytics:fake",
    weights="fake",
    device="cpu",
    score_threshold=0.001,
    max_detections=300,
    library_version="0",
    published_map=None,
)


class RecordingModel:
    def __init__(self, names: dict[int, str]) -> None:
        self.names = names
        self.images: list[NDArray[np.uint8]] = []
        self.options: dict[str, object] = {}

    def predict(self, source: list[NDArray[np.uint8]], **options: object) -> list[SimpleNamespace]:
        self.images = source
        self.options = options
        boxes = SimpleNamespace(
            xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 1.0]]),
            conf=torch.tensor([0.9, 0.4]),
            cls=torch.tensor([0.0, 79.0]),
        )
        return [SimpleNamespace(boxes=boxes) for _ in source]


def test_predict_converts_colors_and_category_ids() -> None:
    model = RecordingModel(dict(enumerate(COCO_CATEGORIES.values())))
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :, 0] = 255

    (result,) = UltralyticsDetector(model, INFO).predict([image])

    assert model.images[0][0, 0].tolist() == [0, 0, 255]
    assert model.options["conf"] == 0.001
    assert result.category_ids.tolist() == [1, 90]


def test_model_with_other_classes_is_rejected() -> None:
    with pytest.raises(DetectorError, match="outside COCO: unicorn"):
        UltralyticsDetector(RecordingModel({0: "person", 1: "unicorn"}), INFO)
