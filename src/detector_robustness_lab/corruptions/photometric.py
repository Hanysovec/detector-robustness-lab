import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import MAX_LEVEL, to_uint8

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
    encoded = np.arange(MAX_LEVEL + 1) / MAX_LEVEL
    light = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
    light = light / 2 ** DARKNESS_STOPS[severity - 1]
    darkened = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)
    table = to_uint8((darkened * MAX_LEVEL).astype(np.float32))
    return table[image]
