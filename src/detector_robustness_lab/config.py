from pathlib import Path
from typing import Self, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from detector_robustness_lab.corruptions.suite import CORRUPTION_NAMES, SEVERITIES

T = TypeVar("T", str, int)


class ConfigError(Exception):
    pass


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    detector: str = "torchvision:fasterrcnn_mobilenet_v3_large_fpn"
    device: str = "auto"
    manifest: Path | None = Path("manifests/coco_val2017_n1000_seed0.json")
    corruptions: tuple[str, ...] = Field(default=CORRUPTION_NAMES, min_length=1)
    severities: tuple[int, ...] = Field(default=SEVERITIES, min_length=1)
    seed: int = 0
    data_dir: Path = Path("data")
    weights_dir: Path = Path("weights")
    output_dir: Path = Path("results")

    @field_validator("corruptions")
    @classmethod
    def _check_corruptions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _check_choices(value, CORRUPTION_NAMES)

    @field_validator("severities")
    @classmethod
    def _check_severities(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        return _check_choices(value, SEVERITIES)

    @classmethod
    def load(cls, path: Path | None, overrides: dict[str, object]) -> Self:
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
            if not isinstance(content, dict | None):
                raise ConfigError(f"{path} must contain a mapping of options")
            return cls.model_validate({**(content or {}), **overrides})
        except yaml.YAMLError as error:
            raise ConfigError(f"{path} is not valid YAML: {error}") from error
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            )
            raise ConfigError(f"invalid configuration: {problems}") from error


def _check_choices(value: tuple[T, ...], allowed: tuple[T, ...]) -> tuple[T, ...]:
    unknown = [item for item in value if item not in allowed]
    if unknown:
        raise ValueError(f"unknown values {unknown}, choose from {list(allowed)}")
    if len(set(value)) != len(value):
        raise ValueError("values must not repeat")
    return value
