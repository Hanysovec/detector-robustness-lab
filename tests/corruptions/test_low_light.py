import numpy as np
import pytest

from detector_robustness_lab.corruptions import low_light as model
from detector_robustness_lab.corruptions.pixels import srgb_decode
from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt


def test_parameters_are_fixed() -> None:
    assert model.STOPS_LOST == (2, 4, 6, 8, 10)
    assert model.STOPS_RESTORED_BY_GAIN == (1, 2, 3, 4, 5)
    assert model.WHITE_ELECTRONS == 10_000
    assert model.READ_NOISE_ELECTRONS == 2.0


@pytest.mark.parametrize("severity", SEVERITIES)
def test_mean_light_matches_darkness_at_the_same_severity(severity: int) -> None:
    grey = np.full((300, 300, 3), 200, dtype=np.uint8)

    result = corrupt(grey, "low_light", severity, seed=0, image_id=1)

    expected = srgb_decode(np.array(200 / 255)) / 2**severity
    assert np.mean(srgb_decode(result / 255)) == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize(
    ("severity", "signal_to_noise"), [(1, 23.1), (2, 11.5), (3, 5.5), (4, 2.4)]
)
def test_noise_of_mid_grey_follows_the_electron_count(
    severity: int, signal_to_noise: float
) -> None:
    grey = np.full((300, 300, 3), 128, dtype=np.uint8)

    light = srgb_decode(corrupt(grey, "low_light", severity, seed=0, image_id=1) / 255)

    assert np.mean(light) / np.std(light) == pytest.approx(signal_to_noise, rel=0.05)


def test_noise_is_independent_between_pixels_and_channels() -> None:
    grey = np.full((200, 200, 3), 128, dtype=np.uint8)

    result = corrupt(grey, "low_light", 3, seed=0, image_id=1).astype(np.float64)

    pairs = [
        (result[:, 1:], result[:, :-1]),
        (result[1:], result[:-1]),
        (result[..., 0], result[..., 1]),
    ]
    for first, second in pairs:
        assert abs(np.corrcoef(first.ravel(), second.ravel())[0, 1]) < 0.02


def test_black_is_lifted_only_by_read_noise() -> None:
    black = np.zeros((200, 200, 3), dtype=np.uint8)

    means = [np.mean(corrupt(black, "low_light", s, seed=0, image_id=1)) for s in SEVERITIES]

    assert np.all(np.diff(means) > 0)
    assert means[0] < 1
    assert means[-1] < 10
