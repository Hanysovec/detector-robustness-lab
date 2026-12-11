import numpy as np
from numpy.typing import NDArray

MAX_LEVEL = 255


def to_uint8(levels: NDArray[np.float32]) -> NDArray[np.uint8]:
    return np.rint(np.clip(levels, 0, MAX_LEVEL)).astype(np.uint8)


def srgb_decode(encoded: NDArray[np.floating]) -> NDArray[np.float64]:
    values = encoded.astype(np.float64)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def srgb_encode(light: NDArray[np.floating]) -> NDArray[np.float64]:
    values = light.astype(np.float64)
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)
