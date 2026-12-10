import numpy as np
import pytest

from detector_robustness_lab.corruptions.suite import corrupt


@pytest.mark.parametrize(
    ("severity", "std"), [(1, 0.08), (2, 0.12), (3, 0.18), (4, 0.26), (5, 0.38)]
)
def test_noise_on_mid_grey_has_the_specified_std(severity: int, std: float) -> None:
    grey = np.full((256, 256, 3), 128, dtype=np.uint8)
    samples = np.random.default_rng(0).normal(128, std * 255, 1_000_000)
    expected = np.clip(samples, 0, 255).std()

    result = corrupt(grey, "gaussian_noise", severity, seed=0, image_id=1).astype(np.float64)

    assert result.mean() == pytest.approx(128, abs=1)
    assert result.std() == pytest.approx(expected, rel=0.01)


def test_noise_is_independent_between_channels() -> None:
    grey = np.full((128, 128, 3), 128, dtype=np.uint8)

    result = corrupt(grey, "gaussian_noise", 1, seed=0, image_id=1)

    correlation = np.corrcoef(result.reshape(-1, 3).T.astype(np.float64))
    assert np.abs(correlation - np.eye(3)).max() < 0.05


@pytest.mark.parametrize("level", [0, 255])
def test_noise_is_clipped_without_wraparound(level: int) -> None:
    flat = np.full((128, 128, 3), level, dtype=np.uint8)

    result = corrupt(flat, "gaussian_noise", 1, seed=0, image_id=1).astype(np.float64)

    assert np.mean(result == level) == pytest.approx(0.5, abs=0.02)
    assert np.abs(result - level).max() < 6 * 0.08 * 255
