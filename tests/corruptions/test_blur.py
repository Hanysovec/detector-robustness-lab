import numpy as np
import pytest

from detector_robustness_lab.corruptions.blur import (
    MOTION_BLUR_MAX_ANGLE,
    MOTION_BLUR_RADIUS_AND_SIGMA,
)
from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt


@pytest.mark.parametrize(("severity", "sigma"), [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6)])
def test_blurred_edge_matches_the_gaussian_kernel(severity: int, sigma: int) -> None:
    image = np.zeros((8, 80, 3), dtype=np.uint8)
    image[:, 40:] = 255
    offsets = np.arange(-4 * sigma, 4 * sigma + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    expected = [255 * weights[column + offsets >= 40].sum() for column in range(80)]

    result = corrupt(image, "gaussian_blur", severity, seed=0, image_id=1)

    assert np.abs(result - np.array(expected)[None, :, None]).max() <= 0.5 + 1e-3


def test_blur_does_not_mix_channels() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[16, 16, 0] = 255
    image[:, :, 2] = 77

    result = corrupt(image, "gaussian_blur", 1, seed=0, image_id=1)

    assert 0 < result[16, 16, 0] < 255
    assert np.all(result[:, :, 1] == 0)
    assert np.all(result[:, :, 2] == 77)


@pytest.mark.parametrize("shape", [(1, 1, 3), (3, 50, 3), (20, 2, 3)])
def test_blur_keeps_flat_images_up_to_the_border(shape: tuple[int, int, int]) -> None:
    image = np.full(shape, 200, dtype=np.uint8)

    np.testing.assert_array_equal(corrupt(image, "gaussian_blur", 5, seed=0, image_id=1), image)


def test_motion_blur_uses_the_imagenet_c_parameters() -> None:
    assert MOTION_BLUR_RADIUS_AND_SIGMA == ((10, 3), (15, 5), (15, 8), (15, 12), (20, 15))
    assert MOTION_BLUR_MAX_ANGLE == 45


@pytest.mark.parametrize("severity", SEVERITIES)
def test_motion_blur_draws_a_centred_streak(severity: int) -> None:
    radius, sigma = MOTION_BLUR_RADIUS_AND_SIGMA[severity - 1]
    image = np.zeros((161, 161, 3), dtype=np.uint8)
    image[60:101, 60:101] = 255
    distances = np.arange(2 * radius + 1)
    weights = np.exp(-0.5 * (distances / sigma) ** 2)
    weights /= weights.sum()
    variance = np.sum(weights * distances**2) - np.sum(weights * distances) ** 2
    rows, columns = np.mgrid[0:161, 0:161]

    for image_id in range(20):
        result = corrupt(image, "motion_blur", severity, seed=0, image_id=image_id)[..., 0]
        mass = result / result.sum()
        row, column = np.sum(mass * rows), np.sum(mass * columns)
        spread = np.sum(mass * ((rows - row) ** 2 + (columns - column) ** 2))
        assert abs(row - 80) < 0.5
        assert abs(column - 80) < 0.5
        assert spread - 2 * (41**2 - 1) / 12 == pytest.approx(variance, rel=0.05, abs=1.5)


def test_motion_blur_angles_stay_within_the_limit() -> None:
    image = np.zeros((101, 101, 3), dtype=np.uint8)
    image[50, 50] = 255
    angles = []
    for image_id in range(200):
        result = corrupt(image, "motion_blur", 5, seed=0, image_id=image_id)[..., 0]
        rows, columns = np.nonzero(result)
        angles.append(np.degrees(np.arctan(np.polyfit(columns, rows, 1)[0])))

    assert -47 < min(angles) < -40
    assert 40 < max(angles) < 47
    assert abs(np.mean(angles)) < 6


@pytest.mark.parametrize("shape", [(1, 1, 3), (3, 50, 3), (20, 2, 3)])
def test_motion_blur_keeps_flat_images_up_to_the_border(shape: tuple[int, int, int]) -> None:
    image = np.full(shape, 200, dtype=np.uint8)

    np.testing.assert_array_equal(corrupt(image, "motion_blur", 5, seed=0, image_id=1), image)


def test_motion_blur_repeats_the_nearest_edge_pixel() -> None:
    image = np.zeros((101, 101, 3), dtype=np.uint8)
    image[:, 0] = 255

    for image_id in range(20):
        result = corrupt(image, "motion_blur", 5, seed=0, image_id=image_id)
        assert np.all(result[:, 0] > 100)
        assert np.all(result[:, -1] == 0)


def test_motion_blur_streak_is_stable_across_releases() -> None:
    image = np.zeros((81, 81, 3), dtype=np.uint8)
    image[40, 40] = 255
    peaks = []
    for image_id in range(4):
        result = corrupt(image, "motion_blur", 5, seed=0, image_id=image_id)[..., 0]
        row, column = np.unravel_index(np.argmax(result), result.shape)
        peaks.append((int(row), int(column)))

    assert peaks == [(43, 46), (40, 46), (34, 49), (38, 50)]
