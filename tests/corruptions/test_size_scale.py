import numpy as np
import pytest
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import REFERENCE_SIDE, size_scale, srgb_decode
from detector_robustness_lab.corruptions.suite import corrupt


def _grey(height: int, width: int, level: int = 128) -> NDArray[np.uint8]:
    return np.full((height, width, 3), level, dtype=np.uint8)


def _halve(image: NDArray[np.generic]) -> NDArray[np.float64]:
    height, width = image.shape[0] // 2, image.shape[1] // 2
    blocks = image[: 2 * height, : 2 * width].reshape(height, 2, width, 2, -1)
    halved: NDArray[np.float64] = blocks.astype(np.float64).mean(axis=(1, 3))
    return halved


@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(480, 640, 1.0), (640, 427, 1.0), (200, 300, 1.0), (720, 1280, 2.0), (1080, 960, 1.6875)],
)
def test_scale_follows_the_longer_side_above_the_reference(
    height: int, width: int, expected: float
) -> None:
    assert REFERENCE_SIDE == 640
    assert size_scale(_grey(height, width)) == pytest.approx(expected)


def test_gaussian_noise_after_halving_matches_the_reference_size() -> None:
    full = corrupt(_grey(720, 1280), "gaussian_noise", 1, seed=0, image_id=1)
    small = corrupt(_grey(360, 640), "gaussian_noise", 1, seed=0, image_id=1)

    assert np.std(_halve(full.astype(np.float64))) == pytest.approx(np.std(small), rel=0.05)


@pytest.mark.parametrize("severity", [1, 2, 3])
def test_low_light_noise_after_halving_matches_the_reference_size(severity: int) -> None:
    full = srgb_decode(corrupt(_grey(720, 1280), "low_light", severity, seed=0, image_id=1) / 255)
    small = srgb_decode(corrupt(_grey(360, 640), "low_light", severity, seed=0, image_id=1) / 255)

    halved = _halve(full)
    assert np.mean(halved) == pytest.approx(np.mean(small), rel=0.02)
    assert np.std(halved) == pytest.approx(np.std(small), rel=0.05)


@pytest.mark.parametrize("name", ["gaussian_blur", "motion_blur"])
def test_blur_after_halving_matches_the_reference_size(name: str) -> None:
    rng = np.random.default_rng(0)
    small_scene = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    scene = np.kron(small_scene, np.ones((8, 8, 1), dtype=np.uint8))
    full = corrupt(scene, name, 2, seed=0, image_id=1)
    small = corrupt(_halve(scene).round().astype(np.uint8), name, 2, seed=0, image_id=1)

    difference = _halve(full.astype(np.float64)) - small
    change = small.astype(np.float64) - _halve(scene)
    assert np.sqrt(np.mean(difference**2)) < 0.2 * np.sqrt(np.mean(change**2))
