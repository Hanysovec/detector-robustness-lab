import numpy as np
import pytest
from numpy.typing import NDArray

from detector_robustness_lab.robustness.samples import BootstrapSamples
from detector_robustness_lab.robustness.score import compute_score
from detector_robustness_lab.robustness.uncertainty import basic_interval, estimate_uncertainty

CLEAN = 0.4
CORRUPTED = {"noise": {1: 0.3, 2: 0.1}, "fog": {1: 0.36, 2: 0.28}}


def _samples(
    clean: NDArray[np.float64], corrupted: dict[str, dict[int, NDArray[np.float64]]]
) -> BootstrapSamples:
    return BootstrapSamples((1, 2), "digest", clean, corrupted)


def test_interval_corrects_a_shift_of_the_samples() -> None:
    samples = np.linspace(0.5, 0.7, 1001)

    interval = basic_interval(0.55, samples)

    assert interval.low == pytest.approx(0.405)
    assert interval.high == pytest.approx(0.595)


def test_interval_does_not_become_negative() -> None:
    interval = basic_interval(0.01, np.linspace(0.0, 0.1, 101))

    assert interval.low == 0
    assert interval.high == pytest.approx(0.0175)


def test_scaling_of_all_conditions_does_not_affect_ratios() -> None:
    factors = np.linspace(0.9, 1.1, 101)
    corrupted = {
        name: {severity: value * factors for severity, value in by_severity.items()}
        for name, by_severity in CORRUPTED.items()
    }

    result = estimate_uncertainty(
        CLEAN, compute_score(CLEAN, CORRUPTED), _samples(CLEAN * factors, corrupted)
    )

    assert result is not None
    assert result.samples == 101
    assert (result.rpc.low, result.rpc.high) == pytest.approx((0.65, 0.65))
    fog = result.retained["fog"][2]
    assert (fog.low, fog.high) == pytest.approx((0.7, 0.7))
    assert (result.mpc.low, result.mpc.high) == pytest.approx((0.26 * 0.905, 0.26 * 1.095))
    assert (result.clean_map.low, result.clean_map.high) == pytest.approx((0.362, 0.438))


def test_averages_are_taken_within_each_sample() -> None:
    rng = np.random.default_rng(0)
    change = rng.normal(0, 0.01, 1000)
    corrupted = {"noise": {1: 0.2 + change}, "fog": {1: 0.2 - change}}
    score = compute_score(CLEAN, {"noise": {1: 0.2}, "fog": {1: 0.2}})

    result = estimate_uncertainty(CLEAN, score, _samples(np.full(1000, CLEAN), corrupted))

    assert result is not None
    assert result.rpc.high - result.rpc.low == pytest.approx(0)
    assert result.per_corruption["noise"].high - result.per_corruption["noise"].low > 0.05


@pytest.mark.parametrize("value", [0.0, float("nan")])
def test_no_intervals_if_a_sample_has_no_clean_map(value: float) -> None:
    samples = np.array([CLEAN, value])
    corrupted = {n: {s: np.full(2, v) for s, v in by.items()} for n, by in CORRUPTED.items()}

    assert (
        estimate_uncertainty(CLEAN, compute_score(CLEAN, CORRUPTED), _samples(samples, corrupted))
        is None
    )
