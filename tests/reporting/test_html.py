import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import pytest

from detector_robustness_lab.evaluation.coco_eval import CocoMetrics
from detector_robustness_lab.reporting.html import render_report, write_report
from detector_robustness_lab.robustness.results import (
    ConditionResult,
    DatasetInfo,
    RobustnessResult,
)
from detector_robustness_lab.robustness.score import ScoreError
from detector_robustness_lab.robustness.uncertainty import Interval, Uncertainty
from detector_robustness_lab.types import DetectorInfo

CURVES = {"gaussian_noise": (0.3, 0.1), "fog": (0.42, 0.28)}


def _metrics(value: float) -> CocoMetrics:
    return CocoMetrics(
        map=value, map_50=value, map_75=value, map_small=None, map_medium=value, map_large=value
    )


def _result(
    curves: Mapping[str, Sequence[float]] = CURVES,
    *,
    name: str = "fake:detector",
    subset_seed: int | None = 0,
    clean: float = 0.4,
) -> RobustnessResult:
    return RobustnessResult(
        tool_version="9.8.7",
        created_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
        detector=DetectorInfo(
            name=name,
            weights="FAKE_WEIGHTS",
            device="cpu",
            score_threshold=0.05,
            max_detections=100,
            library_version="6.5.4",
            published_map=None,
        ),
        dataset=DatasetInfo(
            name="coco-val2017",
            image_count=1000,
            annotations_sha256="ab" * 32,
            subset_seed=subset_seed,
        ),
        corruption_seed=1234,
        library_versions={"numpy": "2.3.1"},
        clean=_metrics(clean),
        conditions=tuple(
            ConditionResult(corruption=corruption, severity=severity, metrics=_metrics(value))
            for corruption, values in curves.items()
            for severity, value in enumerate(values, start=1)
        ),
    )


def _rows(report: str) -> list[list[str]]:
    table = report[report.index("<table>") : report.index("</table>")]
    return [
        re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", table)
    ]


def test_headline_shows_all_three_scores() -> None:
    report = render_report(_result())

    assert re.findall(r'<p class="value">(.*?)</p>', report) == ["68.8%", "27.5", "40.0"]


def test_table_lists_every_condition() -> None:
    assert _rows(render_report(_result())) == [
        ["Severity", "mAP", "mAP50", "Retained mAP"],
        ["Clean", "40.0", "40.0", "100.0%"],
        ["gaussian_noise"],
        ["1", "30.0", "30.0", "75.0%"],
        ["2", "10.0", "10.0", "25.0%"],
        ["fog"],
        ["1", "42.0", "42.0", "105.0%"],
        ["2", "28.0", "28.0", "70.0%"],
    ]


def test_report_contains_reproducibility_details() -> None:
    report = render_report(_result())

    for value in ("9.8.7", "6.5.4", "2.3.1", "1234", "ab" * 32, "2026-01-02 03:04 UTC"):
        assert value in report


def test_subset_caveat_precedes_the_scores() -> None:
    report = render_report(_result(subset_seed=0))

    assert 0 < report.index("Measured on a subset of 1000 images") < report.index("rPC")


def test_full_set_has_no_subset_caveat() -> None:
    report = render_report(_result(subset_seed=None))

    assert "Measured on a subset" not in report
    assert "1000 (full set)" in report


def test_limitations_are_always_stated() -> None:
    for subset_seed in (0, None):
        report = render_report(_result(subset_seed=subset_seed))

        assert "not a safety certification" in report
        assert "Synthetic corruptions are not real conditions" in report
        assert "small subsets overestimate mAP on average" in report.lower().replace("map", "mAP")


def test_report_is_self_contained() -> None:
    report = render_report(_result())

    assert set(re.findall(r'[\w:]+="https?://[^"]*"', report)) == {
        'xmlns="http://www.w3.org/2000/svg"',
        'xmlns:xlink="http://www.w3.org/1999/xlink"',
    }
    assert re.search(r"<(script|img|link|iframe|image)\b|@import|url\((?!#)", report) is None
    assert "<!--" not in report


def test_plot_ids_are_unique_and_resolve() -> None:
    report = render_report(_result())
    ids = re.findall(r'\bid="([^"]+)"', report)

    assert len(ids) == len(set(ids))
    assert set(re.findall(r'(?:href="|url\()#([^")]+)', report)) <= set(ids)


def test_report_is_deterministic_and_ignores_matplotlib_settings() -> None:
    expected = render_report(_result())

    with matplotlib.rc_context({"font.size": 30, "axes.grid": True, "svg.hashsalt": "other"}):
        assert render_report(_result()) == expected
        assert matplotlib.rcParams["font.size"] == 30


def test_each_corruption_has_a_described_plot() -> None:
    report = render_report(_result())

    assert report.count("<svg") == 2
    assert 'aria-label="mAP under fog: clean 40.0, severity 1 42.0, severity 2 28.0"' in report


def test_single_corruption_with_total_failure() -> None:
    report = render_report(_result({"fog": (0.0, 0.0)}))

    assert report.count("<svg") == 1
    assert "Gray lines" not in report
    assert ["2", "0.0", "0.0", "0.0%"] in _rows(report)


def test_missing_metrics_are_marked() -> None:
    report = render_report(_result())

    assert "<dt>Small objects</dt><dd>n/a</dd>" in report
    assert "<dt>Published mAP</dt><dd>n/a</dd>" in report


def test_names_are_escaped() -> None:
    report = render_report(_result({'"><b>$x$': (0.1,)}, name="<script>alert(1)</script>" * 20))

    assert "<script>" not in report
    assert "<b>" not in report
    assert "&lt;script&gt;" in report


def test_zero_clean_map_cannot_be_reported(tmp_path: Path) -> None:
    path = tmp_path / "report.html"

    with pytest.raises(ScoreError):
        write_report(_result(clean=0.0), path)

    assert not path.exists()


def test_write_report_creates_directories(tmp_path: Path) -> None:
    path = tmp_path / "new" / "report.html"

    write_report(_result(), path)

    assert path.read_text(encoding="utf-8") == render_report(_result())


def _with_uncertainty(result: RobustnessResult) -> RobustnessResult:
    uncertainty = Uncertainty(
        samples=123,
        seed=0,
        confidence=0.95,
        clean_map=Interval(low=0.38, high=0.41),
        retained={
            name: {s: Interval(low=0.2, high=0.3 + s / 10) for s in (1, 2)} for name in CURVES
        },
        per_corruption={name: Interval(low=0.45, high=0.55) for name in CURVES},
        rpc=Interval(low=0.66, high=0.69),
        mpc=Interval(low=0.25, high=0.28),
    )
    return result.model_copy(update={"uncertainty": uncertainty})


def test_intervals_are_shown_next_to_the_values() -> None:
    report = render_report(_with_uncertainty(_result()))

    assert re.findall(r'<p class="interval">(.*?)</p>', report) == [
        "95% interval: 66.0% to 69.0%",
        "95% interval: 25.0 to 28.0",
        "95% interval: 38.0 to 41.0",
    ]
    assert "on average (45.0% to 55.0%)" in report
    assert _rows(report)[:5] == [
        ["Severity", "mAP", "mAP50", "Retained mAP", "95% interval"],
        ["Clean", "40.0", "40.0", "100.0%", ""],
        ["gaussian_noise"],
        ["1", "30.0", "30.0", "75.0%", "20.0% to 40.0%"],
        ["2", "10.0", "10.0", "25.0%", "20.0% to 50.0%"],
    ]
    assert "There is no uncertainty estimate" not in report
    assert "they are too narrow" not in report


def test_small_samples_are_marked_as_too_uncertain() -> None:
    result = _with_uncertainty(_result())
    dataset = result.dataset.model_copy(update={"image_count": 999})

    report = render_report(result.model_copy(update={"dataset": dataset}))

    assert "With fewer than 1000 images they are too narrow" in report


def test_results_without_intervals_say_so() -> None:
    report = render_report(_result())

    assert "There is no uncertainty estimate" in report
    assert "interval:" not in report
