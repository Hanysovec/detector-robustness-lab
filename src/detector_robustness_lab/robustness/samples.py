import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FILE_NAME = "samples.npz"


class SamplesError(Exception):
    pass


@dataclass(frozen=True, slots=True, eq=False)
class BootstrapSamples:
    image_ids: tuple[int, ...]
    weights_sha256: str
    clean: NDArray[np.float64]
    corrupted: dict[str, dict[int, NDArray[np.float64]]]

    @property
    def mpc_per_corruption(self) -> dict[str, NDArray[np.float64]]:
        return {
            corruption: np.mean(list(by_severity.values()), axis=0)
            for corruption, by_severity in self.corrupted.items()
        }

    @property
    def mpc(self) -> NDArray[np.float64]:
        return np.asarray(np.mean(list(self.mpc_per_corruption.values()), axis=0))


def weights_sha256(image_weights: NDArray[np.int64]) -> str:
    return hashlib.sha256(image_weights.astype("<i8").tobytes()).hexdigest()


def save_samples(samples: BootstrapSamples, path: Path) -> None:
    conditions = [(name, s) for name, found in samples.corrupted.items() for s in found]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("wb") as stream:
        np.savez(
            stream,
            image_ids=np.array(samples.image_ids, dtype=np.int64),
            weights_sha256=np.array(samples.weights_sha256),
            clean=samples.clean,
            corruptions=np.array([name for name, _ in conditions]),
            severities=np.array([severity for _, severity in conditions], dtype=np.int64),
            corrupted=np.array([samples.corrupted[name][s] for name, s in conditions]),
        )
    partial.replace(path)


def load_samples(path: Path) -> BootstrapSamples:
    if not path.is_file():
        raise SamplesError(
            f"{path} is missing; run the evaluation again with this version, "
            "which reuses cached predictions of the same version"
        )
    corrupted: dict[str, dict[int, NDArray[np.float64]]] = {}
    try:
        with np.load(path) as stored:
            conditions = zip(
                stored["corruptions"].tolist(),
                stored["severities"].tolist(),
                stored["corrupted"],
                strict=True,
            )
            for name, severity, values in conditions:
                corrupted.setdefault(name, {})[severity] = values
            return BootstrapSamples(
                image_ids=tuple(stored["image_ids"].tolist()),
                weights_sha256=str(stored["weights_sha256"]),
                clean=stored["clean"],
                corrupted=corrupted,
            )
    except (KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise SamplesError(f"{path} is not a valid samples file: {error}") from error
