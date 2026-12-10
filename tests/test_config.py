from pathlib import Path

import pytest

from detector_robustness_lab.config import ConfigError, RunConfig

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_committed_config_matches_the_defaults() -> None:
    assert RunConfig.load(DEFAULT_CONFIG, {}) == RunConfig()


def test_overrides_win_over_the_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("seed: 1\ndevice: cpu\n")

    config = RunConfig.load(path, {"seed": 2, "manifest": None})

    assert (config.seed, config.device, config.manifest) == (2, "cpu", None)


def test_empty_file_means_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("")

    assert RunConfig.load(path, {}) == RunConfig()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("unknown_option: 1", "unknown_option"),
        ("corruptions: [rain]", "rain"),
        ("corruptions: []", "corruptions"),
        ("severities: [0]", "severities"),
        ("severities: [1, 1]", "must not repeat"),
        ("- a\n- b", "mapping"),
        ("a: [", "not valid YAML"),
    ],
)
def test_invalid_config_is_explained(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(content)

    with pytest.raises(ConfigError, match=message):
        RunConfig.load(path, {})
