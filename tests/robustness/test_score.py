import pytest

from detector_robustness_lab.robustness.score import ScoreError, compute_score


def test_worked_example_from_the_documentation() -> None:
    score = compute_score(0.40, {"gaussian_noise": {1: 0.30, 2: 0.10}, "fog": {1: 0.36, 2: 0.28}})

    assert score.retained["gaussian_noise"] == pytest.approx({1: 0.75, 2: 0.25})
    assert score.retained["fog"] == pytest.approx({1: 0.90, 2: 0.70})
    assert score.per_corruption == pytest.approx({"gaussian_noise": 0.50, "fog": 0.80})
    assert score.rpc == pytest.approx(0.65)
    assert score.mpc == pytest.approx(0.26)


def test_rpc_equals_mpc_over_clean_map_as_in_the_paper() -> None:
    clean = 0.37
    score = compute_score(clean, {"a": {1: 0.31, 3: 0.2}, "b": {1: 0.11, 3: 0.0}})

    assert score.rpc == pytest.approx(score.mpc / clean)


def test_improvement_under_corruption_is_not_clipped() -> None:
    score = compute_score(0.40, {"brightness": {1: 0.42, 2: 0.38}})

    assert score.retained["brightness"][1] == pytest.approx(1.05)
    assert score.rpc == pytest.approx(1.0)


def test_total_failure_under_corruption_scores_zero() -> None:
    score = compute_score(0.40, {"fog": {1: 0.0}})

    assert (score.rpc, score.mpc) == (0.0, 0.0)


@pytest.mark.parametrize("clean_map", [0.0, -1.0, float("nan")])
def test_clean_map_must_be_positive(clean_map: float) -> None:
    with pytest.raises(ScoreError, match="undefined for a clean mAP"):
        compute_score(clean_map, {"fog": {1: 0.1}})


@pytest.mark.parametrize("corrupted_map", [{}, {"fog": {}}])
def test_empty_input_is_rejected(corrupted_map: dict[str, dict[int, float]]) -> None:
    with pytest.raises(ScoreError, match="at least one severity"):
        compute_score(0.4, corrupted_map)
