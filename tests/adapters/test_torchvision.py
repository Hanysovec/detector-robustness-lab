from pathlib import Path

import numpy as np
import pytest
import torch

from detector_robustness_lab.adapters.torchvision import (
    TorchvisionDetector,
    available_models,
    load,
)
from detector_robustness_lab.types import DetectorError, DetectorInfo

INFO = DetectorInfo(
    name="torchvision:fake",
    weights="fake",
    device="cpu",
    score_threshold=0.05,
    max_detections=100,
    library_version="0",
    published_map=None,
)


class RecordingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        self.inputs = images
        return [
            {
                "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                "scores": torch.tensor([0.9]),
                "labels": torch.tensor([90]),
            }
            for _ in images
        ]


def test_predict_passes_rgb_float_chw_and_keeps_coco_ids() -> None:
    model = RecordingModel()
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :, 0] = 255

    (result,) = TorchvisionDetector(model, INFO).predict([image])

    assert model.inputs[0].shape == (3, 4, 6)
    assert model.inputs[0][:, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert result.category_ids.tolist() == [90]
    assert result.boxes_xyxy.tolist() == [[1.0, 2.0, 3.0, 4.0]]


def test_predict_without_images_returns_nothing() -> None:
    assert TorchvisionDetector(RecordingModel(), INFO).predict([]) == []


def test_only_full_coco_detectors_are_available() -> None:
    models = available_models()

    assert "fasterrcnn_mobilenet_v3_large_fpn" in models
    assert "keypointrcnn_resnet50_fpn" not in models


def test_unknown_model_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DetectorError, match="unknown torchvision model"):
        load("nope", "cpu", tmp_path)
