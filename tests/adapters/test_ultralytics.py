import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from detector_robustness_lab.adapters.ultralytics import UltralyticsDetector, load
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


class FakeRtdetr(RecordingModel):
    pass


def _install_fake_ultralytics(monkeypatch: pytest.MonkeyPatch, model: RecordingModel) -> None:
    modules: dict[str, dict[str, object]] = {
        "ultralytics": {"__version__": "0", "YOLO": lambda *_, **__: model, "RTDETR": FakeRtdetr},
        "ultralytics.models": {},
        "ultralytics.models.yolo": {},
        "ultralytics.models.yolo.detect": {"DetectionPredictor": object},
        "ultralytics.utils": {},
        "ultralytics.utils.events": {"events": SimpleNamespace(enabled=True)},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize(
    ("model_type", "name", "keeps_own_predictor", "published_map"),
    [(FakeRtdetr, "rtdetr-l", True, 0.530), (RecordingModel, "yolo26n", False, 0.409)],
)
def test_only_yolo_models_get_the_nms_predictor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_type: type[RecordingModel],
    name: str,
    keeps_own_predictor: bool,
    published_map: float,
) -> None:
    model = model_type(dict(enumerate(COCO_CATEGORIES.values())))
    _install_fake_ultralytics(monkeypatch, model)
    (tmp_path / f"{name}.pt").write_bytes(b"weights")

    detector = load(name, "cpu", tmp_path)
    detector.predict([np.zeros((4, 6, 3), dtype=np.uint8)])

    assert (model.options["predictor"] is None) == keeps_own_predictor
    assert detector.info.published_map == published_map
