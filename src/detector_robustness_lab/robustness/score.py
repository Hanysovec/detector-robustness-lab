from collections.abc import Mapping
from statistics import fmean

from pydantic import BaseModel, ConfigDict


class ScoreError(Exception):
    pass


class RobustnessScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    retained: dict[str, dict[int, float]]
    per_corruption: dict[str, float]
    rpc: float
    mpc: float


def compute_score(
    clean_map: float, corrupted_map: Mapping[str, Mapping[int, float]]
) -> RobustnessScore:
    if not clean_map > 0:
        raise ScoreError(
            f"the robustness score is undefined for a clean mAP of {clean_map}, "
            "because it is measured relative to the clean mAP"
        )
    if not corrupted_map or not all(corrupted_map.values()):
        raise ScoreError("the robustness score needs at least one severity for every corruption")
    retained = {
        corruption: {severity: value / clean_map for severity, value in by_severity.items()}
        for corruption, by_severity in corrupted_map.items()
    }
    per_corruption = {
        corruption: fmean(by_severity.values()) for corruption, by_severity in retained.items()
    }
    return RobustnessScore(
        retained=retained,
        per_corruption=per_corruption,
        rpc=fmean(per_corruption.values()),
        mpc=fmean(fmean(by_severity.values()) for by_severity in corrupted_map.values()),
    )
