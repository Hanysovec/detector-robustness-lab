import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from detector_robustness_lab.adapters.devices import resolve_device
from detector_robustness_lab.datasets.categories import COCO_CATEGORIES
from detector_robustness_lab.datasets.hashing import file_sha256
from detector_robustness_lab.types import Detections, DetectorError, DetectorInfo

IMAGE_SIZE = 640
SCORE_THRESHOLD = 0.001
NMS_IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 300

PUBLISHED_MAP = {
    "yolo26n": 0.409,
    "yolo26s": 0.486,
    "yolo26m": 0.531,
    "yolo26l": 0.550,
    "yolo26x": 0.575,
    "rtdetr-l": 0.530,
    "rtdetr-x": 0.548,
}


class YoloModel(Protocol):
    names: dict[int, str]

    def predict(self, source: list[NDArray[np.uint8]], **options: object) -> Sequence[Any]: ...


class Predictor(Protocol):
    args: Any
    model: Any

    def construct_results(
        self, preds: object, img: torch.Tensor, orig_imgs: object
    ) -> Sequence[Any]: ...


class UltralyticsDetector:
    def __init__(self, model: YoloModel, info: DetectorInfo, predictor: type | None = None) -> None:
        self._model = model
        self._predictor = predictor
        self._info = info
        self._category_ids = _coco_category_ids(model.names)

    @property
    def info(self) -> DetectorInfo:
        return self._info

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        if not images:
            return []
        results = self._model.predict(
            [np.ascontiguousarray(image[:, :, ::-1]) for image in images],
            imgsz=IMAGE_SIZE,
            conf=self._info.score_threshold,
            iou=NMS_IOU_THRESHOLD,
            max_det=self._info.max_detections,
            device=self._info.device,
            verbose=False,
            predictor=self._predictor,
        )
        return [
            Detections(
                boxes_xyxy=result.boxes.xyxy.cpu().numpy(),
                scores=result.boxes.conf.cpu().numpy(),
                category_ids=self._category_ids[result.boxes.cls.cpu().numpy().astype(np.int64)],
            )
            for result in results
        ]


def load(model_name: str, device: str, weights_dir: Path) -> UltralyticsDetector:
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    try:
        import ultralytics
        from ultralytics.models.yolo.detect import DetectionPredictor
        from ultralytics.utils.events import events
    except ImportError as error:
        raise DetectorError(
            "the ultralytics adapter needs the optional AGPL-3.0 dependency, "
            "install it with: uv sync --extra ultralytics"
        ) from error
    events.enabled = False

    resolved = resolve_device(device)
    is_file = model_name.endswith(".pt")
    weights = Path(model_name) if is_file else weights_dir / f"{model_name}.pt"
    if is_file and not weights.is_file():
        raise DetectorError(f"weights file {weights} does not exist")
    weights_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = ultralytics.YOLO(weights, task="detect")
    except FileNotFoundError as error:
        raise DetectorError(f"unknown ultralytics model {model_name!r}") from error
    info = DetectorInfo(
        name=f"ultralytics:{model_name}",
        weights=f"{weights.name} sha256:{file_sha256(weights)}",
        device=str(resolved),
        score_threshold=SCORE_THRESHOLD,
        max_detections=MAX_DETECTIONS,
        library_version=f"ultralytics {ultralytics.__version__}, torch {torch.__version__}",
        published_map=PUBLISHED_MAP.get(model_name),
    )
    if isinstance(model, ultralytics.RTDETR):
        return UltralyticsDetector(model, info)
    predictor = type(
        "ValidationPredictor", (DetectionPredictor,), {"postprocess": _validation_postprocess}
    )
    return UltralyticsDetector(model, info, predictor)


def _validation_postprocess(
    self: Predictor, preds: object, img: torch.Tensor, orig_imgs: object
) -> Sequence[Any]:
    from ultralytics.utils.nms import non_max_suppression

    kept = non_max_suppression(
        preds,
        self.args.conf,
        self.args.iou,
        multi_label=True,
        max_det=self.args.max_det,
        end2end=getattr(self.model, "end2end", False),
    )
    return self.construct_results(kept, img, orig_imgs)


def _coco_category_ids(names: dict[int, str]) -> NDArray[np.int64]:
    ids = {name: category_id for category_id, name in COCO_CATEGORIES.items()}
    unknown = sorted(set(names.values()) - ids.keys())
    if unknown:
        raise DetectorError(f"model predicts classes outside COCO: {', '.join(unknown[:5])}")
    return np.array([ids[names[index]] for index in range(len(names))], dtype=np.int64)
