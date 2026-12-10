from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from detector_robustness_lab.types import Detections


def save_detections(detections: Mapping[int, Detections], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    found = list(detections.values())
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("wb") as stream:
        np.savez(
            stream,
            image_ids=np.array(list(detections), dtype=np.int64),
            counts=np.array([len(d.scores) for d in found], dtype=np.int64),
            boxes_xyxy=np.concatenate([d.boxes_xyxy for d in found]),
            scores=np.concatenate([d.scores for d in found]),
            category_ids=np.concatenate([d.category_ids for d in found]),
        )
    partial.replace(path)


def load_detections(path: Path, image_ids: Sequence[int]) -> dict[int, Detections] | None:
    if not path.is_file():
        return None
    with np.load(path) as stored:
        if stored["image_ids"].tolist() != list(image_ids):
            return None
        ends = np.cumsum(stored["counts"])[:-1]
        boxes = np.split(stored["boxes_xyxy"], ends)
        scores = np.split(stored["scores"], ends)
        categories = np.split(stored["category_ids"], ends)
    return {
        image_id: Detections(boxes_xyxy=b, scores=s, category_ids=c)
        for image_id, b, s, c in zip(image_ids, boxes, scores, categories, strict=True)
    }
