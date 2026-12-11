from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator

from detector_robustness_lab.robustness.samples import BootstrapSamples
from detector_robustness_lab.robustness.score import RobustnessScore

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
VALIDATED_IMAGES = 1000


class Interval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    low: FiniteFloat
    high: FiniteFloat

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"the interval from {self.low} to {self.high} is reversed")
        return self


class Uncertainty(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    samples: PositiveInt
    seed: int
    confidence: float = Field(gt=0, lt=1)
    clean_map: Interval
    retained: dict[str, dict[int, Interval]]
    per_corruption: dict[str, Interval]
    rpc: Interval
    mpc: Interval


def estimate_uncertainty(
    clean_map: float, score: RobustnessScore, samples: BootstrapSamples
) -> Uncertainty | None:
    clean = samples.clean
    if not np.all(clean > 0):
        return None
    return Uncertainty(
        samples=len(clean),
        seed=BOOTSTRAP_SEED,
        confidence=CONFIDENCE,
        clean_map=basic_interval(clean_map, clean),
        retained={
            corruption: {
                severity: basic_interval(score.retained[corruption][severity], values / clean)
                for severity, values in by_severity.items()
            }
            for corruption, by_severity in samples.corrupted.items()
        },
        per_corruption={
            corruption: basic_interval(score.per_corruption[corruption], values / clean)
            for corruption, values in samples.mpc_per_corruption.items()
        },
        rpc=basic_interval(score.rpc, samples.mpc / clean),
        mpc=basic_interval(score.mpc, samples.mpc),
    )


def basic_interval(estimate: float, samples: NDArray[np.float64]) -> Interval:
    low, high = basic_bounds(estimate, samples)
    return Interval(low=max(0.0, low), high=max(0.0, high))


def basic_bounds(estimate: float, samples: NDArray[np.float64]) -> tuple[float, float]:
    tail = 100 * (1 - CONFIDENCE) / 2
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(2 * estimate - high), float(2 * estimate - low)
