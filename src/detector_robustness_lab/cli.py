from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from detector_robustness_lab import __version__
from detector_robustness_lab.datasets import download, subset
from detector_robustness_lab.datasets.errors import DatasetError

app = typer.Typer(name="drlab", no_args_is_help=True)

DataDir = Annotated[Path, typer.Option(help="Directory with the COCO dataset.")]


@contextmanager
def _report_errors() -> Iterator[None]:
    try:
        yield
    except (DatasetError, OSError) as error:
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
