import subprocess
import sys
from pathlib import Path

import pytest

from detector_robustness_lab.adapters.registry import load_detector
from detector_robustness_lab.types import DetectorError


@pytest.mark.parametrize("spec", ["", "yolo26n", "torchvision:", "other:model"])
def test_invalid_spec_is_rejected(spec: str) -> None:
    with pytest.raises(DetectorError, match="expected <adapter>:<model>"):
        load_detector(spec)


def test_missing_ultralytics_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    with pytest.raises(DetectorError, match="--extra ultralytics"):
        load_detector("ultralytics:yolo26n", "cpu", tmp_path)


def test_core_does_not_import_detector_libraries() -> None:
    code = (
        "import sys, detector_robustness_lab.cli, detector_robustness_lab.adapters.registry;"
        "print(sorted({'torch', 'torchvision', 'ultralytics'} & set(sys.modules)))"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
