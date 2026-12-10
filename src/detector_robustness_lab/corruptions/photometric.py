import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import MAX_LEVEL, to_uint8

BRIGHTNESS_SHIFT = (0.1, 0.2, 0.3, 0.4, 0.5)


def brightness(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    value = image.max(axis=2, keepdims=True).astype(np.float32)
    shifted = np.minimum(value + BRIGHTNESS_SHIFT[severity - 1] * MAX_LEVEL, MAX_LEVEL)
    scaled = image * shifted / np.maximum(value, 1)
    return to_uint8(np.where(value == 0, shifted, scaled))
