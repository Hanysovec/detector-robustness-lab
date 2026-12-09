import torch

from detector_robustness_lab.types import DetectorError


def resolve_device(requested: str) -> torch.device:
    available = ["cpu"]
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    if torch.backends.mps.is_available():
        available.insert(0, "mps")
    if requested == "auto":
        return torch.device(available[0])
    if requested not in available:
        raise DetectorError(
            f"device {requested!r} is not available, choose auto or one of: {', '.join(available)}"
        )
    return torch.device(requested)
