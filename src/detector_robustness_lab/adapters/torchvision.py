from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torchvision
from numpy.typing import NDArray
from torchvision.models import detection, get_model, get_model_weights, list_models

from detector_robustness_lab.adapters.devices import resolve_device
from detector_robustness_lab.types import Detections, DetectorError, DetectorInfo

_COCO_LABEL_COUNT = 91


class TorchvisionDetector:
    def __init__(self, model: torch.nn.Module, info: DetectorInfo) -> None:
        self._device = torch.device(info.device)
        self._model = model.eval().to(self._device)
        self._info = info

    @property
    def info(self) -> DetectorInfo:
        return self._info

    @torch.inference_mode()
    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        if not images:
            return []
        outputs = self._model([self._to_tensor(image) for image in images])
        return [
            Detections(
                boxes_xyxy=output["boxes"].cpu().numpy(),
                scores=output["scores"].cpu().numpy(),
                category_ids=output["labels"].cpu().numpy(),
            )
            for output in outputs
        ]

    def _to_tensor(self, image: NDArray[np.uint8]) -> torch.Tensor:
        tensor = torch.tensor(image, device=self._device)
        return tensor.permute(2, 0, 1).to(torch.float32) / 255


def available_models() -> list[str]:
    return [
        name
        for name in list_models(module=detection)
        if len(get_model_weights(name).DEFAULT.meta["categories"]) == _COCO_LABEL_COUNT
    ]


def load(model_name: str, device: str, weights_dir: Path) -> TorchvisionDetector:
    models = available_models()
    if model_name not in models:
        raise DetectorError(
            f"unknown torchvision model {model_name!r}, choose one of: {', '.join(models)}"
        )
    resolved = resolve_device(device)
    weights = get_model_weights(model_name).DEFAULT
    with _hub_dir(weights_dir):
        model = get_model(model_name, weights=weights)
    head = getattr(model, "roi_heads", model)
    info = DetectorInfo(
        name=f"torchvision:{model_name}",
        weights=str(weights),
        device=str(resolved),
        score_threshold=head.score_thresh,
        max_detections=head.detections_per_img,
        library_version=f"torchvision {torchvision.__version__}, torch {torch.__version__}",
        published_map=round(weights.meta["_metrics"]["COCO-val2017"]["box_map"] / 100, 4),
    )
    return TorchvisionDetector(model, info)


@contextmanager
def _hub_dir(path: Path) -> Iterator[None]:
    previous = torch.hub.get_dir()
    torch.hub.set_dir(path)
    try:
        yield
    finally:
        torch.hub.set_dir(previous)
