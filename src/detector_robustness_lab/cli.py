from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from detector_robustness_lab import __version__
from detector_robustness_lab.adapters.registry import load_detector
from detector_robustness_lab.config import ConfigError, RunConfig
from detector_robustness_lab.datasets import download, subset
from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.evaluation import baseline as baseline_evaluation
from detector_robustness_lab.reporting.html import write_report
from detector_robustness_lab.robustness.results import ResultError, read_result, write_result
from detector_robustness_lab.robustness.runner import run_robustness
from detector_robustness_lab.robustness.score import ScoreError
from detector_robustness_lab.robustness.uncertainty import VALIDATED_IMAGES, Interval
from detector_robustness_lab.types import DetectorError

app = typer.Typer(name="drlab", no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Directory with the COCO dataset.")]

_EXPECTED_ERRORS = (
    ConfigError,
    DatasetError,
    DetectorError,
    ResultError,
    ScoreError,
    OSError,
)


@contextmanager
def _report_errors() -> Iterator[None]:
    try:
        yield
    except _EXPECTED_ERRORS as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"drlab {__version__}")
        raise typer.Exit


@app.callback(help="Stress-test object detectors against image corruptions.")
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    return None


@app.command(help="Download and verify COCO val2017 images and annotations.")
def download_data(data_dir: DataDir = Path("data")) -> None:
    with _report_errors():
        for asset in download.COCO_VAL2017:
            downloaded = download.ensure_asset(asset, data_dir)
            status = "downloaded and verified" if downloaded else "already present, verified"
            typer.echo(f"{data_dir / asset.path}: {status}")


@app.command(help="Create a reproducible subset of COCO val2017 image IDs.")
def make_subset(
    size: Annotated[int, typer.Option(min=1, help="Number of images.")] = 1000,
    seed: Annotated[int, typer.Option(help="Seed of the selection.")] = 0,
    data_dir: DataDir = Path("data"),
    output: Annotated[
        Path | None,
        typer.Option(help="Manifest path. Default: manifests/coco_val2017_n<size>_seed<seed>.json"),
    ] = None,
) -> None:
    path = output or Path("manifests") / f"coco_val2017_n{size}_seed{seed}.json"
    with _report_errors():
        manifest = subset.build_manifest(data_dir / download.ANNOTATIONS_PATH, size, seed)
        written = subset.write_manifest(manifest, path)
    typer.echo(f"{path}: {'written' if written else 'already up to date'}")


@app.command(help="Evaluate a detector on clean images and compare it with its published mAP.")
def baseline(
    detector: Annotated[
        str, typer.Option(help="Detector as <adapter>:<model>.")
    ] = "torchvision:fasterrcnn_mobilenet_v3_large_fpn",
    device: Annotated[str, typer.Option(help="auto, mps, cuda or cpu.")] = "auto",
    manifest: Annotated[Path, typer.Option(help="Subset manifest.")] = Path(
        "manifests/coco_val2017_n1000_seed0.json"
    ),
    full: Annotated[bool, typer.Option("--full", help="Use all images, not the subset.")] = False,
    data_dir: DataDir = Path("data"),
    weights_dir: Annotated[Path, typer.Option(help="Directory for model weights.")] = Path(
        "weights"
    ),
) -> None:
    with _report_errors():
        images = baseline_evaluation.select_images(
            data_dir, None if full else subset.read_manifest(manifest)
        )
        loaded = load_detector(detector, device, weights_dir)
        metrics = baseline_evaluation.evaluate_baseline(loaded, data_dir, images)

    typer.echo(f"Detector: {loaded.info.name} on {loaded.info.device}")
    typer.echo(f"Images:   {len(images)}")
    typer.echo(f"mAP:      {metrics.map:.2%}")
    typer.echo(f"mAP50:    {metrics.map_50:.2%}")
    if loaded.info.published_map is None:
        typer.echo("No published mAP is known for this model, nothing to compare.")
        return
    comparison = baseline_evaluation.compare_with_published(
        metrics.map, loaded.info.published_map, len(images)
    )
    typer.echo(
        f"Published mAP: {comparison.published:.2%}, deviation {comparison.deviation * 100:+.2f} "
        f"points, tolerance {comparison.tolerance * 100:.2f}"
    )
    if comparison.within_tolerance:
        typer.echo("OK: the deviation is within tolerance.")
    else:
        typer.echo("Warning: the baseline deviates noticeably from the published value.", err=True)


@app.command(help="Measure how much mAP a detector keeps on corrupted images.")
def run(
    config: Annotated[
        Path | None, typer.Option(help="YAML configuration. Options below override it.")
    ] = None,
    detector: Annotated[str | None, typer.Option(help="Detector as <adapter>:<model>.")] = None,
    device: Annotated[str | None, typer.Option(help="auto, mps, cuda or cpu.")] = None,
    manifest: Annotated[Path | None, typer.Option(help="Subset manifest.")] = None,
    full: Annotated[bool, typer.Option("--full", help="Use all images, not a subset.")] = False,
    seed: Annotated[int | None, typer.Option(help="Seed of the corruptions.")] = None,
    data_dir: Annotated[Path | None, typer.Option(help="Directory with the COCO dataset.")] = None,
    weights_dir: Annotated[Path | None, typer.Option(help="Directory for model weights.")] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Directory for results.")] = None,
    fresh: Annotated[
        bool, typer.Option("--fresh", help="Ignore cached predictions from an earlier run.")
    ] = False,
) -> None:
    if full and manifest is not None:
        raise typer.BadParameter("--full and --manifest cannot be combined")
    options: dict[str, object | None] = {
        "detector": detector,
        "device": device,
        "manifest": manifest,
        "seed": seed,
        "data_dir": data_dir,
        "weights_dir": weights_dir,
        "output_dir": output_dir,
    }
    overrides = {name: value for name, value in options.items() if value is not None}
    if full:
        overrides["manifest"] = None
    with _report_errors():
        settings = RunConfig.load(config, overrides)
        selected = subset.read_manifest(settings.manifest) if settings.manifest else None
        images = baseline_evaluation.select_images(settings.data_dir, selected)
        loaded = load_detector(settings.detector, settings.device, settings.weights_dir)
        result, directory = run_robustness(loaded, settings, images, selected, fresh)
        score = result.score
        uncertainty = result.uncertainty
        write_result(result, directory / "result.json")
        write_report(result, directory / "report.html")

    typer.echo(f"Detector:  {loaded.info.name} on {loaded.info.device}")
    typer.echo(f"Images:    {len(images)}")
    if uncertainty:
        note = "" if len(images) >= VALIDATED_IMAGES else ", too narrow for so few images"
        typer.echo(f"Intervals: {uncertainty.confidence:.0%} confidence, in brackets{note}")
    else:
        typer.echo("Intervals: none, too few images with detected objects")
    clean_interval = _interval(uncertainty.clean_map if uncertainty else None)
    typer.echo(f"Clean mAP: {result.clean.map:.2%}{clean_interval}")
    typer.echo(f"mPC:       {score.mpc:.2%}{_interval(uncertainty.mpc if uncertainty else None)}")
    typer.echo(f"rPC:       {score.rpc:.2%}{_interval(uncertainty.rpc if uncertainty else None)}")
    for name, retained in score.per_corruption.items():
        interval = _interval(uncertainty.per_corruption[name] if uncertainty else None)
        typer.echo(f"  {name:<18}{retained:.2%}{interval}")
    typer.echo(f"Report:    {directory / 'report.html'}")


@app.command(help="Render the HTML report again from a result file.")
def report(
    result: Annotated[Path, typer.Argument(help="Path to result.json.")],
    output: Annotated[
        Path | None, typer.Option(help="HTML path. Default: report.html next to the result.")
    ] = None,
) -> None:
    path = output or result.with_name("report.html")
    with _report_errors():
        write_report(read_result(result), path)
    typer.echo(f"Report: {path}")


def _interval(interval: Interval | None) -> str:
    return f" [{interval.low:.2%}, {interval.high:.2%}]" if interval else ""
