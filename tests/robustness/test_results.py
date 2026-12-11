import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from detector_robustness_lab.evaluation.coco_eval import CocoMetrics
from detector_robustness_lab.robustness.results import (
    ConditionResult,
    DatasetInfo,
    ResultError,
    RobustnessResult,
    read_result,
    write_result,
)
from detector_robustness_lab.robustness.score import ScoreError
from detector_robustness_lab.robustness.uncertainty import Interval, Uncertainty
from detector_robustness_lab.types import DetectorInfo

CONDITIONS = {("noise", 1): 0.3, ("noise", 2): 0.1, ("fog", 2): 0.28, ("fog", 1): 0.36}


def _metrics(value: float) -> CocoMetrics:
    return CocoMetrics(
        map=value, map_50=value, map_75=value, map_small=None, map_medium=value, map_large=value
    )


def _result(clean: float = 0.4) -> RobustnessResult:
    return RobustnessResult(
        tool_version="0.1.0",
        created_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
        detector=DetectorInfo(
            name="fake:detector",
            weights="none",
            device="cpu",
            score_threshold=0.05,
            max_detections=100,
            library_version="1.0",
            published_map=None,
        ),
        dataset=DatasetInfo(
            name="coco-val2017", image_count=10, annotations_sha256="ab" * 32, subset_seed=0
        ),
        corruption_seed=0,
        library_versions={"numpy": "2.3"},
        clean=_metrics(clean),
        conditions=tuple(
            ConditionResult(corruption=corruption, severity=severity, metrics=_metrics(value))
            for (corruption, severity), value in CONDITIONS.items()
        ),
    )


def _change(path: Path, changes: dict[str, object]) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


@pytest.fixture
def written(tmp_path: Path) -> Path:
    path = tmp_path / "result.json"
    write_result(_result(), path)
    return path


def test_result_survives_a_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "new" / "directory" / "result.json"

    write_result(_result(), path)

    assert read_result(path) == _result()


def test_file_contains_the_score(written: Path) -> None:
    score = json.loads(written.read_text())["score"]

    assert score["rpc"] == pytest.approx(0.65)
    assert score["mpc"] == pytest.approx(0.26)
    assert score["per_corruption"] == pytest.approx({"noise": 0.5, "fog": 0.8})


@pytest.mark.parametrize(
    ("conditions", "message"),
    [
        ([], "no corrupted conditions"),
        ([("fog", 1), ("fog", 1)], "fog at severity 1 appears more than once"),
        ([("fog", 1), ("fog", 2), ("noise", 1)], "the same severities"),
        ([("fog", 0)], "greater than 0"),
    ],
)
def test_inconsistent_conditions_are_rejected(
    conditions: list[tuple[str, int]], message: str
) -> None:
    content = _result().model_dump()
    content["conditions"] = [
        {"corruption": corruption, "severity": severity, "metrics": _metrics(0.1)}
        for corruption, severity in conditions
    ]

    with pytest.raises(ValidationError, match=message):
        RobustnessResult.model_validate(content)


def test_zero_clean_map_writes_no_file(tmp_path: Path) -> None:
    path = tmp_path / "result.json"

    with pytest.raises(ScoreError, match="undefined"):
        write_result(_result(clean=0.0), path)

    assert not path.exists()


@pytest.mark.parametrize("content", [b"{", b"\xff\xfe\xfd", b"[]", b'{"schema_version": 1}'])
def test_unrelated_files_are_rejected(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.json"
    path.write_bytes(content)

    with pytest.raises(ResultError, match=r"broken\.json is not"):
        read_result(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema_version": 3}, "schema_version: Input should be 1 or 2"),
        ({"unknown": 1}, "unknown: Extra inputs are not permitted"),
        ({"created_at": "2026-01-02T03:04:00"}, "created_at: Input should have timezone info"),
        ({"conditions": []}, "no corrupted conditions"),
        ({"score": None}, "not a valid robustness result"),
    ],
)
def test_invalid_content_is_explained(
    written: Path, changes: dict[str, object], message: str
) -> None:
    _change(written, changes)

    with pytest.raises(ResultError, match=message):
        read_result(written)


def test_edited_score_is_rejected(written: Path) -> None:
    score = json.loads(written.read_text())["score"]
    _change(written, {"score": {**score, "rpc": 0.99}})

    with pytest.raises(ResultError, match="does not match the metrics"):
        read_result(written)


def test_zero_clean_map_in_a_file_is_rejected(written: Path) -> None:
    clean = json.loads(written.read_text())["clean"]
    _change(written, {"clean": {**clean, "map": 0}})

    with pytest.raises(ResultError, match="undefined for a clean mAP"):
        read_result(written)


def _uncertainty(corruptions: tuple[str, ...] = ("noise", "fog")) -> Uncertainty:
    interval = Interval(low=0.1, high=0.9)
    return Uncertainty(
        samples=10,
        seed=0,
        confidence=0.95,
        clean_map=interval,
        retained={name: {1: interval, 2: interval} for name in corruptions},
        per_corruption=dict.fromkeys(corruptions, interval),
        rpc=interval,
        mpc=interval,
    )


def test_uncertainty_survives_a_round_trip(tmp_path: Path) -> None:
    result = _result().model_copy(update={"uncertainty": _uncertainty()})

    write_result(result, tmp_path / "result.json")

    assert read_result(tmp_path / "result.json") == result


def test_results_of_version_1_are_still_readable(written: Path) -> None:
    content = json.loads(written.read_text())
    del content["uncertainty"]
    written.write_text(json.dumps({**content, "schema_version": 1}))

    result = read_result(written)

    assert result.schema_version == 1
    assert result.uncertainty is None


def test_uncertainty_must_cover_the_same_conditions(written: Path) -> None:
    _change(written, {"uncertainty": _uncertainty(("noise",)).model_dump()})

    with pytest.raises(ResultError, match="does not cover the same conditions"):
        read_result(written)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rpc": {"low": 0.9, "high": 0.1}}, "is reversed"),
        ({"rpc": {"low": 0.1, "high": float("nan")}}, "finite number"),
        ({"confidence": 7}, "less than 1"),
    ],
)
def test_invalid_intervals_are_rejected(
    written: Path, changes: dict[str, object], message: str
) -> None:
    _change(written, {"uncertainty": {**_uncertainty().model_dump(), **changes}})

    with pytest.raises(ResultError, match=message):
        read_result(written)
