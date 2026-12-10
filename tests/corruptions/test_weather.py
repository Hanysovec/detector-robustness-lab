import numpy as np
import pytest
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt
from detector_robustness_lab.corruptions.weather import FOG_STRENGTH_AND_DECAY, plasma_fractal


def _reference_plasma(side: int, decay: float, seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    field = np.zeros((side, side))
    amplitude = 1.0
    step = side
    while step >= 2:
        half = step // 2
        diagonal = [(-half, -half), (-half, half), (half, -half), (half, half)]
        straight = [(-half, 0), (half, 0), (0, -half), (0, half)]
        for first_row, first_column, offsets in [
            (half, half, diagonal),
            (0, half, straight),
            (half, 0, straight),
        ]:
            for row in range(first_row, side, step):
                for column in range(first_column, side, step):
                    near = [field[(row + r) % side, (column + c) % side] for r, c in offsets]
                    field[row, column] = sum(near) / 4 + rng.uniform(-amplitude, amplitude)
        step = half
        amplitude /= decay**2
    return (field - np.min(field)) / np.ptp(field)


@pytest.mark.parametrize("decay", [1.4, 2.0])
@pytest.mark.parametrize("side", [2, 4, 32])
def test_plasma_matches_a_loop_implementation(side: int, decay: float) -> None:
    result = plasma_fractal(side, decay, np.random.default_rng(3))

    np.testing.assert_allclose(result, _reference_plasma(side, decay, seed=3), atol=1e-12)


def test_fog_uses_the_imagenet_c_parameters() -> None:
    assert FOG_STRENGTH_AND_DECAY == ((1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4))


def test_fog_distortion_grows_with_severity_on_average() -> None:
    columns = np.arange(64, dtype=np.uint8) * 4
    image = np.broadcast_to(columns[:, np.newaxis], (64, 64, 3)).copy()
    errors = [
        np.mean(
            [
                (corrupt(image, "fog", s, seed=0, image_id=i) - image.astype(np.float64)) ** 2
                for i in range(200)
            ]
        )
        for s in SEVERITIES
    ]

    assert errors[0] > 0
    assert np.all(np.diff(errors) > 0)


@pytest.mark.parametrize("severity", SEVERITIES)
def test_fog_on_white_covers_the_expected_range(severity: int) -> None:
    strength, _ = FOG_STRENGTH_AND_DECAY[severity - 1]
    white = np.full((64, 64, 3), 255, dtype=np.uint8)

    result = corrupt(white, "fog", severity, seed=0, image_id=1)

    assert np.min(result) == round(255 / (1 + strength))
    assert np.max(result) == 255
    assert np.all(np.ptp(result, axis=2) == 0)


@pytest.mark.parametrize("severity", SEVERITIES)
def test_fog_scales_contrast_by_strength(severity: int) -> None:
    strength, _ = FOG_STRENGTH_AND_DECAY[severity - 1]
    image = np.zeros((50, 70, 3), dtype=np.uint8)
    image[..., 0] = 255
    image[..., 1] = 55

    result = corrupt(image, "fog", severity, seed=0, image_id=1).astype(int)

    contrast = result[..., 0] - result[..., 1]
    assert np.all(np.abs(contrast - 200 / (1 + strength)) <= 1)


def test_fog_leaves_a_black_image_black() -> None:
    black = np.zeros((8, 8, 3), dtype=np.uint8)

    assert not np.any(corrupt(black, "fog", 5, seed=0, image_id=1))


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 5, 3), (640, 427, 3), (512, 512, 3)])
def test_fog_accepts_any_image_size(shape: tuple[int, int, int]) -> None:
    image = np.full(shape, 100, dtype=np.uint8)

    assert corrupt(image, "fog", 3, seed=0, image_id=1).shape == shape


def test_fog_depends_on_seed_and_image() -> None:
    white = np.full((64, 64, 3), 255, dtype=np.uint8)
    reference = corrupt(white, "fog", 1, seed=0, image_id=1)

    assert not np.array_equal(reference, corrupt(white, "fog", 1, seed=1, image_id=1))
    assert not np.array_equal(reference, corrupt(white, "fog", 1, seed=0, image_id=2))


def test_fog_is_stable_across_releases() -> None:
    grey = np.full((3, 4, 3), 128, dtype=np.uint8)

    result = corrupt(grey, "fog", 5, seed=0, image_id=9)

    assert result[..., 0].ravel().tolist() == [52, 60, 71, 83, 128, 115, 59, 18, 127, 50, 41, 34]
