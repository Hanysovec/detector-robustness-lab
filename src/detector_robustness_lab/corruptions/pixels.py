import numpy as np
from numpy.typing import NDArray

MAX_LEVEL = 255


def to_uint8(levels: NDArray[np.float32]) -> NDArray[np.uint8]:
    return np.rint(np.clip(levels, 0, MAX_LEVEL)).astype(np.uint8)
