import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from detector_robustness_lab.corruptions.pixels import size_scale, to_uint8

GAUSSIAN_BLUR_SIGMA = (1, 2, 3, 4, 6)
MOTION_BLUR_RADIUS_AND_SIGMA = ((10, 3), (15, 5), (15, 8), (15, 12), (20, 15))
MOTION_BLUR_MAX_ANGLE = 45


def gaussian_blur(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    levels: NDArray[np.float32] = gaussian_filter(
        image,
        sigma=GAUSSIAN_BLUR_SIGMA[severity - 1] * size_scale(image),
        axes=(0, 1),
        output=np.float32,
        mode="nearest",
        truncate=4.0,
    )
    return to_uint8(levels)


def motion_blur(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    scale = size_scale(image)
    radius = round(MOTION_BLUR_RADIUS_AND_SIGMA[severity - 1][0] * scale)
    sigma = MOTION_BLUR_RADIUS_AND_SIGMA[severity - 1][1] * scale
    angle = np.deg2rad(rng.uniform(-MOTION_BLUR_MAX_ANGLE, MOTION_BLUR_MAX_ANGLE))
    distances = np.arange(2 * radius + 1)
    weights = np.exp(-(distances**2) / (2 * sigma**2))
    weights /= np.sum(weights)
    centred = distances - np.sum(weights * distances)
    rows = np.rint(centred * np.sin(angle)).astype(int)
    columns = np.rint(centred * np.cos(angle)).astype(int)
    margin = 2 * radius
    padded = np.pad(image, ((margin, margin), (margin, margin), (0, 0)), mode="edge")
    padded = padded.astype(np.float32)
    height, width = image.shape[:2]
    levels = np.zeros(image.shape, dtype=np.float32)
    for weight, row, column in zip(weights, rows + margin, columns + margin, strict=True):
        levels += np.float32(weight) * padded[row : row + height, column : column + width]
    return to_uint8(levels)
