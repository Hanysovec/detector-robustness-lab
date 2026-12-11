import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from typer.testing import CliRunner

from detector_robustness_lab import cli
from detector_robustness_lab.types import Detections, DetectorInfo


class BrightnessSensitiveDetector:
    def __init__(self) -> None:
        self.info = DetectorInfo("fake:sensitive", "none", "cpu", 0.0, 100, "0", None)
        self.calls = 0

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        self.calls += len(images)
        return [self._detect(image) for image in images]

    def _detect(self, image: NDArray[np.uint8]) -> Detections:
        boxes = [] if image.mean() > 150 else [[10, 10, 60, 60]]
        return Detections(
            boxes_xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
            scores=np.full(len(boxes), 0.9, dtype=np.float32),
            category_ids=np.ones(len(boxes), dtype=np.int64),
        )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    Image.new("RGB", (100, 80), (100, 100, 100)).save(root / "val2017" / "1.jpg")
    box = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]}
    content = {
        "images": [{"id": 1, "file_name": "1.jpg"}],
        "annotations": [{**box, "area": 2500, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps(content))
    return root


def test_run_scores_caches_and_reports(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = BrightnessSensitiveDetector()
    monkeypatch.setattr(cli, "load_detector", lambda *_: detector)
    config = tmp_path / "config.yaml"
    config.write_text("corruptions: [brightness, jpeg_compression]\nseverities: [1, 5]\n")
    results = tmp_path / "results"
    args = ["run", "--full", "--config", str(config)]
    args += ["--data-dir", str(data_dir), "--output-dir", str(results)]

    first = CliRunner().invoke(cli.app, args)

    assert first.exit_code == 0, first.output
    assert "rPC:       75.00% [75.00%, 75.00%]" in first.stdout
    assert detector.calls == 5
    (directory,) = results.iterdir()
    assert {p.name for p in directory.iterdir()} == {"predictions", "report.html", "result.json"}

    CliRunner().invoke(cli.app, args)
    assert detector.calls == 5

    CliRunner().invoke(cli.app, [*args, "--fresh"])
    assert detector.calls == 10

    before = (directory / "report.html").read_text()
    (directory / "report.html").unlink()
    rendered = CliRunner().invoke(cli.app, ["report", str(directory / "result.json")])
    assert rendered.exit_code == 0
    assert (directory / "report.html").read_text() == before


def test_run_stops_after_the_clean_pass_if_nothing_is_detected(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (100, 80), (255, 255, 255)).save(data_dir / "val2017" / "1.jpg")
    detector = BrightnessSensitiveDetector()
    monkeypatch.setattr(cli, "load_detector", lambda *_: detector)

    result = CliRunner().invoke(
        cli.app,
        ["run", "--full", "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "results")],
    )

    assert result.exit_code == 1
    assert "clean mAP is 0" in result.stderr
    assert detector.calls == 1


def test_run_rejects_conflicting_options() -> None:
    result = CliRunner().invoke(cli.app, ["run", "--full", "--manifest", "x.json"])

    assert result.exit_code == 2


def test_report_explains_a_broken_result_file(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_text("{}")

    result = CliRunner().invoke(cli.app, ["report", str(path)])

    assert result.exit_code == 1
    assert "Error:" in result.stderr
