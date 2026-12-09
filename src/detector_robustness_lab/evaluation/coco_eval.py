import io
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pydantic import BaseModel, ConfigDict

from detector_robustness_lab.types import Detections


class CocoMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    map: float
    map_50: float
    map_75: float
    map_small: float | None
    map_medium: float | None
    map_large: float | None


class CocoEvaluator:
    def __init__(self, annotations_path: Path) -> None:
        with redirect_stdout(io.StringIO()):
            self._ground_truth = COCO(str(annotations_path))

    def evaluate(self, detections: Mapping[int, Detections]) -> CocoMetrics:
        if not self._ground_truth.getAnnIds(imgIds=list(detections), iscrowd=False):
            raise ValueError("the evaluated images contain no annotated objects")
        with redirect_stdout(io.StringIO()):
            evaluation = COCOeval(self._ground_truth, self._to_coco(detections), "bbox")
            evaluation.params.imgIds = sorted(detections)
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        values = [float(value) for value in evaluation.stats[:6]]
        small, medium, large = (None if value < 0 else value for value in values[3:])
        return CocoMetrics(
            map=values[0],
            map_50=values[1],
            map_75=values[2],
            map_small=small,
            map_medium=medium,
            map_large=large,
        )

    def _to_coco(self, detections: Mapping[int, Detections]) -> COCO:
        results = [
            {
                "image_id": image_id,
                "category_id": int(category_id),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            }
            for image_id, found in detections.items()
            for (x1, y1, x2, y2), score, category_id in zip(
                found.boxes_xyxy, found.scores, found.category_ids, strict=True
            )
        ]
        if results:
            return self._ground_truth.loadRes(results)
        empty = COCO()
        empty.dataset = {**self._ground_truth.dataset, "annotations": []}
        empty.createIndex()
        return empty
