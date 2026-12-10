import io
import re
from collections.abc import Mapping, Sequence

import matplotlib
from matplotlib.figure import Figure

SERIES = "#257de0"
CONTEXT = "#c2c2c2"
SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"

CSS_VARIABLES = {
    SERIES: "--series",
    CONTEXT: "--context",
    SURFACE: "--surface",
    INK: "--ink",
    MUTED: "--muted",
    GRID: "--grid",
}

Curve = Mapping[int, float]


def degradation_plots(clean_map: float, corrupted_map: Mapping[str, Curve]) -> dict[str, str]:
    curves = {
        corruption: {0: clean_map, **dict(sorted(by_severity.items()))}
        for corruption, by_severity in corrupted_map.items()
    }
    top = 100 * max(value for curve in curves.values() for value in curve.values())
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update({"svg.fonttype": "none", "font.size": 10})
        return {
            corruption: _degradation_plot(
                curve,
                [other for name, other in curves.items() if name != corruption],
                top,
                f"plot{index}",
            )
            for index, (corruption, curve) in enumerate(curves.items(), start=1)
        }


def _degradation_plot(curve: Curve, others: Sequence[Curve], top: float, prefix: str) -> str:
    matplotlib.rcParams["svg.hashsalt"] = prefix
    figure = Figure(figsize=(4.4, 2.6), facecolor="none")
    figure.subplots_adjust(left=0.12, right=0.9, bottom=0.2, top=0.97)
    axes = figure.add_subplot(facecolor="none")
    severities = list(curve)
    for other in others:
        axes.plot(severities, [100 * other[s] for s in severities], color=CONTEXT, linewidth=1)
    values = [100 * curve[s] for s in severities]
    axes.plot(
        severities,
        values,
        color=SERIES,
        linewidth=2,
        solid_capstyle="round",
        solid_joinstyle="round",
        marker="o",
        markersize=8,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        clip_on=False,
        zorder=3,
    )
    axes.annotate(
        f"{values[0]:.1f}",
        (severities[0], values[0]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        color=INK,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1},
    )
    axes.annotate(
        f"{values[-1]:.1f}",
        (severities[-1], values[-1]),
        xytext=(9, 0),
        textcoords="offset points",
        va="center",
        color=INK,
        annotation_clip=False,
    )
    axes.set_xlim(-0.3, severities[-1])
    axes.set_ylim(0, 1.18 * top)
    axes.set_xticks(severities)
    axes.locator_params(axis="y", nbins=5)
    axes.set_xlabel("Severity (0 = clean)", color=MUTED)
    axes.set_ylabel("mAP", color=MUTED)
    axes.tick_params(length=0, pad=7, labelcolor=MUTED)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(CONTEXT)
    return _inline_svg(figure, prefix)


def _inline_svg(figure: Figure, prefix: str) -> str:
    buffer = io.StringIO()
    figure.savefig(
        buffer,
        format="svg",
        metadata={"Date": None, "Creator": None, "Format": None, "Type": None},
    )
    document = buffer.getvalue()
    svg = document[document.index("<svg") :]
    svg = re.sub(r'(\bid="|href="#|url\(#)', rf"\g<1>{prefix}-", svg)
    for color, variable in CSS_VARIABLES.items():
        svg = svg.replace(color, f"var({variable})")
    return svg
