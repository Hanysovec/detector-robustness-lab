from collections.abc import Mapping
from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator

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
    clean_map: float,
    score: RobustnessScore,
    clean_samples: NDArray[np.float64],
    corrupted_samples: Mapping[str, Mapping[int, NDArray[np.float64]]],
) -> Uncertainty | None:
    if not np.all(clean_samples > 0):
        return None
    by_corruption = {
        corruption: np.mean(list(by_severity.values()), axis=0)
        for corruption, by_severity in corrupted_samples.items()
    }
    mpc = np.mean(list(by_corruption.values()), axis=0)
    return Uncertainty(
        samples=len(clean_samples),
        seed=BOOTSTRAP_SEED,
        confidence=CONFIDENCE,
        clean_map=basic_interval(clean_map, clean_samples),
        retained={
            corruption: {
                severity: basic_interval(
                    score.retained[corruption][severity], samples / clean_samples
                )
                for severity, samples in by_severity.items()
            }
            for corruption, by_severity in corrupted_samples.items()
        },
        per_corruption={
            corruption: basic_interval(score.per_corruption[corruption], samples / clean_samples)
            for corruption, samples in by_corruption.items()
        },
        rpc=basic_interval(score.rpc, mpc / clean_samples),
        mpc=basic_interval(score.mpc, mpc),
    )


def basic_interval(estimate: float, samples: NDArray[np.float64]) -> Interval:
    tail = 100 * (1 - CONFIDENCE) / 2
    low, high = np.percentile(samples, [tail, 100 - tail])
    return Interval(low=max(0.0, 2 * estimate - high), high=max(0.0, 2 * estimate - low))
