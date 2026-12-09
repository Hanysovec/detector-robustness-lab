from typing import Annotated

import typer

from detector_robustness_lab import __version__

app = typer.Typer(name="drlab", no_args_is_help=True)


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
