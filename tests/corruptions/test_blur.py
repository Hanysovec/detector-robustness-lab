import numpy as np
import pytest

from detector_robustness_lab.corruptions.suite import corrupt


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
