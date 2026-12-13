import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import (
    MAX_LEVEL,
    size_scale,
    srgb_decode,
    srgb_encode,
    to_uint8,
)

STOPS_LOST = (2, 4, 6, 8, 10)
STOPS_RESTORED_BY_GAIN = (1, 2, 3, 4, 5)
WHITE_ELECTRONS = 10_000
READ_NOISE_ELECTRONS = 2.0


def low_light(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    return capture(
        image,
        STOPS_LOST[severity - 1],
        STOPS_RESTORED_BY_GAIN[severity - 1],
        rng,
        size_scale(image),
    )


def capture(
    image: NDArray[np.uint8],
    stops_lost: float,
    stops_restored: float,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> NDArray[np.uint8]:
    white = WHITE_ELECTRONS / scale**2
    expected = white / 2**stops_lost * srgb_decode(np.arange(MAX_LEVEL + 1) / MAX_LEVEL)
    read_noise = READ_NOISE_ELECTRONS / scale
    electrons = rng.poisson(expected[image]) + rng.normal(0, read_noise, image.shape)
    light = electrons * 2**stops_restored / white
    levels = srgb_encode(np.clip(light, 0, 1)) * MAX_LEVEL
    return to_uint8(levels.astype(np.float32))
