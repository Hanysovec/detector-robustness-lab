import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import MAX_LEVEL, size_scale, to_uint8

GAUSSIAN_NOISE_STD = (0.08, 0.12, 0.18, 0.26, 0.38)


def gaussian_noise(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    levels = rng.standard_normal(image.shape, dtype=np.float32)
    levels *= GAUSSIAN_NOISE_STD[severity - 1] * size_scale(image) * MAX_LEVEL
    levels += image
    return to_uint8(levels)
