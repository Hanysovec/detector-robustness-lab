from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class DetectorError(Exception):
    pass


@dataclass(frozen=True, slots=True, eq=False)
class Detections:
    boxes_xyxy: NDArray[np.float32]
    scores: NDArray[np.float32]
    category_ids: NDArray[np.int64]

    def __post_init__(self) -> None:
        count = len(self.scores)
        if (
            self.boxes_xyxy.shape != (count, 4)
            or self.scores.shape != (count,)
            or self.category_ids.shape != (count,)
        ):
            raise ValueError(
                "inconsistent detection shapes: "
                f"boxes {self.boxes_xyxy.shape}, scores {self.scores.shape}, "
                f"categories {self.category_ids.shape}"
            )


@dataclass(frozen=True, slots=True)
class DetectorInfo:
    name: str
    weights: str
    device: str
    score_threshold: float
    max_detections: int
    library_version: str
    published_map: float | None


class Detector(Protocol):
    @property
    def info(self) -> DetectorInfo: ...

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]: ...
