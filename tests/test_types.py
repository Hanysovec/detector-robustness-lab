import numpy as np
import pytest

from detector_robustness_lab.types import Detections


def test_detections_reject_inconsistent_shapes() -> None:
    with pytest.raises(ValueError, match="inconsistent detection shapes"):
        Detections(
            boxes_xyxy=np.zeros((2, 4), dtype=np.float32),
            scores=np.zeros(1, dtype=np.float32),
            category_ids=np.zeros(2, dtype=np.int64),
        )
