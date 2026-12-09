from typer.testing import CliRunner

from detector_robustness_lab import __version__
from detector_robustness_lab.cli import app


def test_cli_reports_package_version() -> None:
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"drlab {__version__}"
