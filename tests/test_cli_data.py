from pathlib import Path

import pytest
from typer.testing import CliRunner

from detector_robustness_lab.cli import app
from detector_robustness_lab.datasets import download
from detector_robustness_lab.datasets.hashing import content_sha256
from detector_robustness_lab.datasets.subset import read_manifest


def test_make_subset_writes_manifest(tiny_data_dir: Path, tmp_path: Path) -> None:
    output = tmp_path / "subset.json"
    args = ["make-subset", "--size", "2", "--data-dir", str(tiny_data_dir), "--output", str(output)]

    first = CliRunner().invoke(app, args)
    second = CliRunner().invoke(app, args)

    assert (first.exit_code, second.exit_code) == (0, 0)
    assert "already up to date" in second.stdout
    assert read_manifest(output).size == 2


def test_make_subset_without_data_fails_cleanly(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["make-subset", "--data-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "Error:" in result.stderr


def test_download_data_verifies_existing_files(
    tiny_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset = download.Asset(
        url="file:///does-not-exist.zip",
        archive_sha256="",
        path=download.ANNOTATIONS_PATH,
        content_sha256=content_sha256(tiny_data_dir / download.ANNOTATIONS_PATH),
    )
    monkeypatch.setattr(download, "COCO_VAL2017", (asset,))

    result = CliRunner().invoke(app, ["download-data", "--data-dir", str(tiny_data_dir)])

    assert result.exit_code == 0
    assert "already present, verified" in result.stdout
