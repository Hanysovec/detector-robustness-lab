from datetime import UTC
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from detector_robustness_lab.reporting.plots import degradation_plots
from detector_robustness_lab.robustness.results import ConditionResult, RobustnessResult
from detector_robustness_lab.robustness.uncertainty import Interval

VALIDATED_IMAGES = 1000


def render_report(result: RobustnessResult) -> str:
    score = result.score
    conditions: dict[str, list[ConditionResult]] = {}
    for condition in sorted(result.conditions, key=lambda c: c.severity):
        conditions.setdefault(condition.corruption, []).append(condition)
    plots = degradation_plots(
        result.clean.map,
        {
            corruption: {c.severity: c.metrics.map for c in conditions[corruption]}
            for corruption in score.per_corruption
        },
    )
    environment = Environment(
        loader=PackageLoader("detector_robustness_lab", "reporting/templates"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    environment.filters["points"] = _points
    environment.filters["percent"] = _percent
    environment.filters["points_interval"] = _points_interval
    environment.filters["percent_interval"] = _percent_interval
    return environment.get_template("report.html.jinja").render(
        result=result,
        score=score,
        uncertainty=result.uncertainty,
        confidence=f"{result.uncertainty.confidence:.0%}" if result.uncertainty else None,
        validated_images=VALIDATED_IMAGES,
        created_at=result.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        conditions=conditions,
        plots={corruption: Markup(svg) for corruption, svg in plots.items()},
        severities=sorted({c.severity for c in result.conditions}),
    )


def write_report(result: RobustnessResult, path: Path) -> None:
    report = render_report(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}"


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _points_interval(interval: Interval) -> str:
    return f"{_points(interval.low)} to {_points(interval.high)}"


def _percent_interval(interval: Interval) -> str:
    return f"{_percent(interval.low)} to {_percent(interval.high)}"
