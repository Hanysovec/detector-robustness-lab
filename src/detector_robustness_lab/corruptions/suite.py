import hashlib
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.blur import gaussian_blur, motion_blur
from detector_robustness_lab.corruptions.compression import jpeg_compression
from detector_robustness_lab.corruptions.low_light import low_light
from detector_robustness_lab.corruptions.noise import gaussian_noise
from detector_robustness_lab.corruptions.photometric import brightness, darkness
from detector_robustness_lab.corruptions.weather import fog

Corruption = Callable[[NDArray[np.uint8], int, np.random.Generator], NDArray[np.uint8]]

_CORRUPTIONS: dict[str, Corruption] = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "brightness": brightness,
    "darkness": darkness,
    "low_light": low_light,
    "fog": fog,
    "jpeg_compression": jpeg_compression,
}

CORRUPTION_NAMES: tuple[str, ...] = tuple(_CORRUPTIONS)
SEVERITIES: tuple[int, ...] = (1, 2, 3, 4, 5)


class CorruptionError(Exception):
    pass


def corrupt(
    image: NDArray[np.uint8], name: str, severity: int, *, seed: int, image_id: int
) -> NDArray[np.uint8]:
    if name not in _CORRUPTIONS:
        raise CorruptionError(
            f"unknown corruption {name!r}, choose one of: {', '.join(CORRUPTION_NAMES)}"
        )
    if severity not in SEVERITIES:
        raise CorruptionError(
            f"unknown severity {severity!r}, choose one of: {', '.join(map(str, SEVERITIES))}"
        )
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise CorruptionError(
            "expected an RGB uint8 image of shape (height, width, 3), "
            f"got {image.dtype} with shape {image.shape}"
        )
    return _CORRUPTIONS[name](image, severity, _generator(seed, image_id, name, severity))


def _generator(seed: int, image_id: int, name: str, severity: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{image_id}:{name}:{severity}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
