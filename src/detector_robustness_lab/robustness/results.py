import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)

from detector_robustness_lab.evaluation.coco_eval import CocoMetrics
from detector_robustness_lab.robustness.score import RobustnessScore, ScoreError, compute_score
from detector_robustness_lab.robustness.uncertainty import Uncertainty
from detector_robustness_lab.types import DetectorInfo

SCORE_KEY = "score"


class ResultError(Exception):
    pass


class ConditionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    corruption: str = Field(min_length=1)
    severity: PositiveInt
    metrics: CocoMetrics


class DatasetInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    image_count: PositiveInt
    annotations_sha256: str
    subset_seed: int | None


class RobustnessResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1, 2] = 2
    tool_version: str
    created_at: AwareDatetime
    detector: DetectorInfo
    dataset: DatasetInfo
    corruption_seed: int
    library_versions: dict[str, str]
    clean: CocoMetrics
    conditions: tuple[ConditionResult, ...]
    uncertainty: Uncertainty | None = None

    @model_validator(mode="after")
    def _check_conditions(self) -> Self:
        if not self.conditions:
            raise ValueError("there are no corrupted conditions")
        severities: dict[str, set[int]] = {}
        for condition in self.conditions:
            seen = severities.setdefault(condition.corruption, set())
            if condition.severity in seen:
                raise ValueError(
                    f"{condition.corruption} at severity {condition.severity} "
                    "appears more than once"
                )
            seen.add(condition.severity)
        first, expected = next(iter(severities.items()))
        for corruption, found in severities.items():
            if found != expected:
                raise ValueError(
                    "every corruption needs the same severities, but "
                    f"{first} has {sorted(expected)} and {corruption} has {sorted(found)}"
                )
        if self.uncertainty is not None:
            covered = {name: set(found) for name, found in self.uncertainty.retained.items()}
            if covered != severities or set(self.uncertainty.per_corruption) != set(severities):
                raise ValueError("the uncertainty does not cover the same conditions")
        return self

    @property
    def score(self) -> RobustnessScore:
        return score_conditions(self.clean, self.conditions)


def score_conditions(clean: CocoMetrics, conditions: Sequence[ConditionResult]) -> RobustnessScore:
    corrupted_map: dict[str, dict[int, float]] = {}
    for condition in conditions:
        by_severity = corrupted_map.setdefault(condition.corruption, {})
        by_severity[condition.severity] = condition.metrics.map
    return compute_score(clean.map, corrupted_map)


def write_result(result: RobustnessResult, path: Path) -> None:
    content = {
        **result.model_dump(mode="json"),
        SCORE_KEY: result.score.model_dump(mode="json"),
    }
    text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def read_result(path: Path) -> RobustnessResult:
    try:
        content = json.loads(path.read_bytes())
    except ValueError as error:
        raise ResultError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(content, dict) or SCORE_KEY not in content:
        raise ResultError(f"{path} is not a robustness result: it contains no score")
    stored = content.pop(SCORE_KEY)
    try:
        result = RobustnessResult.model_validate(content)
        score = result.score
        stored_score = RobustnessScore.model_validate(stored)
    except ValidationError as error:
        raise ResultError(f"{path} is not a valid robustness result: {_describe(error)}") from error
    except ScoreError as error:
        raise ResultError(f"{path} is not a valid robustness result: {error}") from error
    if stored_score != score:
        raise ResultError(f"{path} is inconsistent: the stored score does not match the metrics")
    return result


def _describe(error: ValidationError) -> str:
    return "; ".join(
        ": ".join(filter(None, (".".join(map(str, item["loc"])), item["msg"])))
        for item in error.errors()
    )
