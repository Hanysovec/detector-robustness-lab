from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from detector_robustness_lab.types import Detector, DetectorError

ADAPTER_MODULES = {
    "torchvision": "detector_robustness_lab.adapters.torchvision",
    "ultralytics": "detector_robustness_lab.adapters.ultralytics",
}


def load_detector(spec: str, device: str = "auto", weights_dir: Path = Path("weights")) -> Detector:
    adapter, _, model = spec.partition(":")
    if adapter not in ADAPTER_MODULES or not model:
        raise DetectorError(
            f"unknown detector {spec!r}, expected <adapter>:<model> "
            f"with adapter one of: {', '.join(ADAPTER_MODULES)}"
        )
    load: Callable[[str, str, Path], Detector] = import_module(ADAPTER_MODULES[adapter]).load
    return load(model, device, weights_dir)
