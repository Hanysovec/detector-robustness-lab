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


class FixedDetector:
    def __init__(self, published_map: float | None) -> None:
        self.info = DetectorInfo("fake:fixed", "none", "cpu", 0.0, 100, "0", published_map)

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        assert all(image.shape == (80, 100, 3) for image in images)
        return [
            Detections(
                boxes_xyxy=np.array([[10, 10, 60, 60]], dtype=np.float32),
                scores=np.array([0.9], dtype=np.float32),
                category_ids=np.array([1], dtype=np.int64),
            )
            for _ in images
        ]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    (tmp_path / "val2017").mkdir()
    (tmp_path / "annotations").mkdir()
    Image.new("L", (100, 80)).save(tmp_path / "val2017" / "1.jpg")
    box = {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]}
    content = {
        "images": [{"id": 1, "file_name": "1.jpg"}],
        "annotations": [{**box, "area": 2500, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    (tmp_path / "annotations" / "instances_val2017.json").write_text(json.dumps(content))
    return tmp_path


@pytest.mark.parametrize(
    ("published", "stdout", "stderr"),
    [(1.0, "OK: the deviation", ""), (0.1, "", "Warning: the baseline"), (None, "nothing to", "")],
)
def test_baseline_compares_with_published_map(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    published: float | None,
    stdout: str,
    stderr: str,
) -> None:
    monkeypatch.setattr(cli, "load_detector", lambda *_: FixedDetector(published))
    monkeypatch.setattr("detector_robustness_lab.evaluation.baseline.VAL2017_SIZE", 1)

    result = CliRunner().invoke(cli.app, ["baseline", "--full", "--data-dir", str(data_dir)])

    assert result.exit_code == 0
    assert "mAP:      100.00%" in result.stdout
    assert stdout in result.stdout
    assert stderr in result.stderr
