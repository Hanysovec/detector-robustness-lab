from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.robustness.results import RobustnessResult, read_result
from detector_robustness_lab.robustness.samples import FILE_NAME, BootstrapSamples, load_samples
from detector_robustness_lab.robustness.uncertainty import (
    VALIDATED_IMAGES,
    basic_bounds,
    estimate_uncertainty,
)


class ComparisonError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Difference:
    name: str
    first: float
    second: float
    low: float
    high: float

    @property
    def value(self) -> float:
        return self.first - self.second

    @property
    def higher(self) -> Literal["A", "B"] | None:
        if self.low > 0:
            return "A"
        return "B" if self.high < 0 else None


@dataclass(frozen=True, slots=True)
class Comparison:
    first: RobustnessResult
    second: RobustnessResult
    confidence: float
    differences: tuple[Difference, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Run:
    result: RobustnessResult
    samples: BootstrapSamples
    confidence: float

    def scores(self) -> dict[str, tuple[float, NDArray[np.float64]]]:
        score = self.result.score
        clean = self.samples.clean
        mpc = self.samples.mpc
        return {
            "Clean mAP": (self.result.clean.map, clean),
            "mPC": (score.mpc, mpc),
            "rPC": (score.rpc, mpc / clean),
            **{
                name: (score.per_corruption[name], values / clean)
                for name, values in self.samples.mpc_per_corruption.items()
            },
        }


def compare_results(first: Path, second: Path) -> Comparison:
    runs = (_load_run(first), _load_run(second))
    _check_comparable(*runs)
    first_scores, second_scores = (run.scores() for run in runs)
    differences = []
    for name, (first_value, first_samples) in first_scores.items():
        second_value, second_samples = second_scores[name]
        low, high = basic_bounds(first_value - second_value, first_samples - second_samples)
        differences.append(Difference(name, first_value, second_value, low, high))
    return Comparison(
        first=runs[0].result,
        second=runs[1].result,
        confidence=runs[0].confidence,
        differences=tuple(differences),
        notes=_notes(runs[0].result, runs[1].result),
    )


def _load_run(path: Path) -> _Run:
    result = read_result(path)
    if result.uncertainty is None:
        raise ComparisonError(f"{path} contains no intervals, so it cannot be compared")
    samples = load_samples(path.with_name(FILE_NAME))
    if estimate_uncertainty(result.clean.map, result.score, samples) != result.uncertainty:
        raise ComparisonError(f"{path.with_name(FILE_NAME)} does not belong to {path.name}")
    return _Run(result, samples, result.uncertainty.confidence)


def _check_comparable(first: _Run, second: _Run) -> None:
    expected, found = _protocol(first), _protocol(second)
    different = [name for name in expected if expected[name] != found[name]]
    if different:
        raise ComparisonError(f"the results use different {', '.join(different)}")


def _protocol(run: _Run) -> dict[str, object]:
    return {
        "annotations": run.result.dataset.annotations_sha256,
        "images": run.samples.image_ids,
        "corruptions or severities": {(c.corruption, c.severity) for c in run.result.conditions},
        "corruption seeds": run.result.corruption_seed,
        "bootstrap samples": run.samples.weights_sha256,
        "confidence levels": run.confidence,
    }


def _notes(first: RobustnessResult, second: RobustnessResult) -> tuple[str, ...]:
    notes = []
    if first.tool_version != second.tool_version:
        notes.append(
            f"The results come from different versions of drlab ({first.tool_version} and "
            f"{second.tool_version}), whose corruptions may differ."
        )
    if first.library_versions != second.library_versions:
        notes.append("The results were computed with different library versions or platforms.")
    if first.dataset.image_count < VALIDATED_IMAGES:
        notes.append(f"With fewer than {VALIDATED_IMAGES} images the intervals are too narrow.")
    return tuple(notes)
