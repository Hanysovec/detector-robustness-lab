import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from detector_robustness_lab.corruptions.pixels import to_uint8

GAUSSIAN_BLUR_SIGMA = (1, 2, 3, 4, 6)


def gaussian_blur(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    levels: NDArray[np.float32] = gaussian_filter(
        image,
        sigma=GAUSSIAN_BLUR_SIGMA[severity - 1],
        axes=(0, 1),
        output=np.float32,
        mode="nearest",
        truncate=4.0,
    )
    return to_uint8(levels)
