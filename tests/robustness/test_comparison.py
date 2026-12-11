from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from detector_robustness_lab.evaluation.coco_eval import CocoMetrics
from detector_robustness_lab.robustness.comparison import (
    ComparisonError,
    Difference,
    compare_results,
)
from detector_robustness_lab.robustness.results import (
    ConditionResult,
    DatasetInfo,
    RobustnessResult,
    write_result,
)
from detector_robustness_lab.robustness.samples import (
    BootstrapSamples,
    SamplesError,
    load_samples,
    save_samples,
)
from detector_robustness_lab.robustness.score import compute_score
from detector_robustness_lab.robustness.uncertainty import estimate_uncertainty
from detector_robustness_lab.types import DetectorInfo

SHARED = np.random.default_rng(0).normal(0, 0.02, 1000)
OWN = np.random.default_rng(1).normal(0, 0.001, 1000)


def _metrics(value: float) -> CocoMetrics:
    return CocoMetrics(
        map=value, map_50=value, map_75=value, map_small=None, map_medium=None, map_large=None
    )


def _write(
    directory: Path,
    clean: float,
    fog: float,
    *,
    images: tuple[int, ...] = (1, 2),
    weights: str = "digest",
    annotations: str = "ab" * 32,
    seed: int = 0,
    severity: int = 1,
    version: str = "0.3.0",
    with_uncertainty: bool = True,
) -> Path:
    samples = BootstrapSamples(
        images, weights, clean + SHARED, {"fog": {severity: fog + SHARED + OWN * clean}}
    )
    score = compute_score(clean, {"fog": {severity: fog}})
    result = RobustnessResult(
        tool_version=version,
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
        detector=DetectorInfo(f"fake:{clean}", "none", "cpu", 0.05, 100, "1", None),
        dataset=DatasetInfo(
            name="coco", image_count=1000, annotations_sha256=annotations, subset_seed=0
        ),
        corruption_seed=seed,
        library_versions={"numpy": "2"},
        clean=_metrics(clean),
        conditions=(ConditionResult(corruption="fog", severity=severity, metrics=_metrics(fog)),),
        uncertainty=estimate_uncertainty(clean, score, samples) if with_uncertainty else None,
    )
    write_result(result, directory / "result.json")
    save_samples(samples, directory / "samples.npz")
    return directory / "result.json"


def test_samples_survive_a_round_trip(tmp_path: Path) -> None:
    samples = BootstrapSamples(
        (3, 5), "digest", SHARED, {"fog": {1: SHARED, 5: OWN}, "noise": {1: OWN, 5: SHARED}}
    )

    save_samples(samples, tmp_path / "samples.npz")
    loaded = load_samples(tmp_path / "samples.npz")

    assert (loaded.image_ids, loaded.weights_sha256) == ((3, 5), "digest")
    assert np.array_equal(loaded.clean, SHARED)
    assert np.array_equal(loaded.corrupted["fog"][5], OWN)
    assert np.array_equal(loaded.corrupted["noise"][5], SHARED)


@pytest.mark.parametrize("content", [b"", b"nonsense"])
def test_broken_samples_are_rejected(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "samples.npz"
    path.write_bytes(content)

    with pytest.raises(SamplesError, match="not a valid samples file"):
        load_samples(path)


def test_shared_variation_cancels_out(tmp_path: Path) -> None:
    first = _write(tmp_path / "a", 0.40, 0.30)
    second = _write(tmp_path / "b", 0.41, 0.30)

    comparison = compare_results(first, second)

    clean, mpc, _, _ = comparison.differences
    assert clean.name == "Clean mAP"
    assert clean.value == pytest.approx(-0.01)
    assert (clean.low, clean.high) == pytest.approx((-0.01, -0.01))
    assert clean.higher == "B"
    assert mpc.low < 0 < mpc.high
    assert mpc.higher is None
    assert comparison.notes == ()


def test_swapping_the_detectors_mirrors_the_result(tmp_path: Path) -> None:
    first = _write(tmp_path / "a", 0.40, 0.30)
    second = _write(tmp_path / "b", 0.50, 0.30)

    forward = compare_results(first, second).differences
    backward = compare_results(second, first).differences

    assert [row.name for row in forward] == ["Clean mAP", "mPC", "rPC", "fog"]
    for row, mirrored in zip(forward, backward, strict=True):
        assert (row.low, row.high) == pytest.approx((-mirrored.high, -mirrored.low))
    assert (forward[2].higher, backward[2].higher) == ("A", "B")


@pytest.mark.parametrize(
    ("low", "high", "higher"),
    [(0.1, 0.2, "A"), (-0.2, -0.1, "B"), (-0.1, 0.1, None), (0.0, 0.0, None)],
)
def test_a_difference_is_clear_only_without_zero(
    low: float, high: float, higher: str | None
) -> None:
    assert Difference("rPC", 0.0, 0.0, low, high).higher == higher


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"images": (1, 3)}, "different images"),
        ({"weights": "other"}, "different bootstrap samples"),
        ({"annotations": "cd" * 32}, "different annotations"),
        ({"seed": 1}, "different corruption seeds"),
        ({"severity": 2}, "different corruptions or severities"),
        ({"with_uncertainty": False}, "contains no intervals"),
    ],
)
def test_incomparable_results_are_rejected(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    first = _write(tmp_path / "a", 0.40, 0.30)
    second = _write(tmp_path / "b", 0.41, 0.30, **change)  # type: ignore[arg-type]

    with pytest.raises(ComparisonError, match=message):
        compare_results(first, second)


def test_samples_of_another_run_are_rejected(tmp_path: Path) -> None:
    first = _write(tmp_path / "a", 0.40, 0.30)
    second = _write(tmp_path / "b", 0.50, 0.30)
    second.with_name("samples.npz").replace(first.with_name("samples.npz"))

    with pytest.raises(ComparisonError, match="does not belong to"):
        compare_results(first, first)


def test_different_versions_are_noted(tmp_path: Path) -> None:
    first = _write(tmp_path / "a", 0.40, 0.30)
    second = _write(tmp_path / "b", 0.41, 0.30, version="0.4.0")

    (note,) = compare_results(first, second).notes

    assert "0.3.0 and 0.4.0" in note
