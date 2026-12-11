import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import (
    MAX_LEVEL,
    srgb_decode,
    srgb_encode,
    to_uint8,
)

BRIGHTNESS_SHIFT = (0.1, 0.2, 0.3, 0.4, 0.5)
DARKNESS_STOPS = (1, 2, 3, 4, 5)


def brightness(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    value = image.max(axis=2, keepdims=True).astype(np.float32)
    shifted = np.minimum(value + BRIGHTNESS_SHIFT[severity - 1] * MAX_LEVEL, MAX_LEVEL)
    scaled = image * shifted / np.maximum(value, 1)
    return to_uint8(np.where(value == 0, shifted, scaled))


def darkness(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    return underexpose(image, DARKNESS_STOPS[severity - 1])


def underexpose(image: NDArray[np.uint8], stops: float) -> NDArray[np.uint8]:
    light = srgb_decode(np.arange(MAX_LEVEL + 1) / MAX_LEVEL)
    darkened = srgb_encode(light / 2**stops)
    table = to_uint8((darkened * MAX_LEVEL).astype(np.float32))
    return table[image]
