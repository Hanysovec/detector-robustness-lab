import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from numpy.typing import NDArray
from rich.progress import track

from detector_robustness_lab import __version__
from detector_robustness_lab.adapters.registry import load_detector
from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt
from detector_robustness_lab.datasets.images import load_rgb
from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator
from detector_robustness_lab.evaluation.resampling import resampling_weights
from detector_robustness_lab.robustness.cache import load_detections, save_detections
from detector_robustness_lab.robustness.uncertainty import CONFIDENCE, basic_bounds
from detector_robustness_lab.types import Detections, Detector
from detector_robustness_lab.validation import bdd100k

SEED = 0
BOOTSTRAP_SAMPLES = 1000
SYNTHETIC = ("darkness", "low_light")
SCOPES = {"all": None, "city": bdd100k.CITY}
COCO_PREDICTION = {"low_light": (1.9, 0.6, 3.3), "darkness": (3.7, 2.3, 5.2)}
SAMPLES_FILE = "samples.npz"
RESULT_FILE = "result.json"
COMPARISON_FILE = "comparison.json"

ImageSource = Callable[[int], NDArray[np.uint8]]


def image_sets(frames: Sequence[bdd100k.Frame], ids: Mapping[str, int]) -> dict[str, list[int]]:
    return {
        f"{group}/{scope}": sorted(ids[f.name] for f in bdd100k.select(frames, group, scene))
        for scope, scene in SCOPES.items()
        for group in bdd100k.GROUPS
    }


def synthetic_names() -> list[str]:
    return [f"{name}_{severity}" for name in SYNTHETIC for severity in SEVERITIES]


def sources(directory: Path, names: Mapping[int, str]) -> dict[str, ImageSource]:
    def real(image_id: int) -> NDArray[np.uint8]:
        return load_rgb(directory / f"{names[image_id]}.jpg")

    def synthetic(name: str, severity: int) -> ImageSource:
        def source(image_id: int) -> NDArray[np.uint8]:
            return corrupt(real(image_id), name, severity, seed=SEED, image_id=image_id)

        return source

    return {
        "real": real,
        **{f"{n}_{s}": synthetic(n, s) for n in SYNTHETIC for s in SEVERITIES},
    }


def detect(
    detector: Detector, image_ids: Sequence[int], source: ImageSource, cache: Path
) -> dict[int, Detections]:
    detections = load_detections(cache, image_ids)
    if detections is None:
        detections = {
            image_id: detector.predict([source(image_id)])[0]
            for image_id in track(image_ids, description=cache.stem)
        }
        save_detections(detections, cache)
    return detections


def set_weights(sets: Mapping[str, Sequence[int]]) -> dict[str, NDArray[np.int64]]:
    return {
        key: resampling_weights(len(ids), BOOTSTRAP_SAMPLES, SEED + position)
        for position, (key, ids) in enumerate(sorted(sets.items()))
    }


def measure(
    evaluator: CocoEvaluator,
    detections: Mapping[str, Mapping[int, Detections]],
    sets: Mapping[str, Sequence[int]],
    weights: Mapping[str, NDArray[np.int64]],
) -> dict[str, tuple[float, NDArray[np.float64]]]:
    measured = {}
    for key, ids in sets.items():
        group, scope = key.split("/")
        names = ["real", *synthetic_names()] if group == bdd100k.REFERENCE else ["real"]
        for name in names:
            found = {i: detections[name][i] for i in ids}
            metrics, samples = evaluator.evaluate_resampled(found, weights[key])
            label = group if name == "real" else name
            measured[f"{label}/{scope}"] = (metrics.map, samples)
    return measured


def retained(
    measured: Mapping[str, tuple[float, NDArray[np.float64]]],
) -> dict[str, tuple[float, NDArray[np.float64]]]:
    shares = {}
    for key, (value, samples) in measured.items():
        label, scope = key.split("/")
        if label == bdd100k.REFERENCE:
            continue
        reference, reference_samples = measured[f"{bdd100k.REFERENCE}/{scope}"]
        shares[key] = (value / reference, samples / reference_samples)
    return shares


def describe(value: float, samples: NDArray[np.float64]) -> dict[str, float]:
    low, high = basic_bounds(value, samples)
    return {"value": value, "low": low, "high": high}


def summarise(
    measured: Mapping[str, tuple[float, NDArray[np.float64]]], sets: Mapping[str, Sequence[int]]
) -> dict[str, Any]:
    shares = retained(measured)
    night = describe(*shares["night/all"])
    return {
        "images": {key: len(ids) for key, ids in sets.items()},
        "map": {key: describe(*pair) for key, pair in measured.items()},
        "retained": {key: describe(*pair) for key, pair in shares.items()},
        "night_costs_accuracy": night["high"] < 1,
    }


def compare(first: Path, second: Path) -> dict[str, Any]:
    results = [json.loads((d / RESULT_FILE).read_text(encoding="utf-8")) for d in (first, second)]
    if results[0]["weights_sha256"] != results[1]["weights_sha256"]:
        raise ValueError("the two runs used different bootstrap samples")
    shares = []
    for directory in (first, second):
        shares.append(retained(load_measured(directory / SAMPLES_FILE)))
    differences = {
        key: describe(shares[0][key][0] - shares[1][key][0], shares[0][key][1] - shares[1][key][1])
        for key in sorted(shares[0])
    }
    night = differences["night/all"]
    if night["low"] > 0:
        verdict = "confirmed"
    elif night["high"] < 0:
        verdict = "contradicted"
    else:
        verdict = "unclear"
    return {
        "first": results[0]["detector"],
        "second": results[1]["detector"],
        "confidence": CONFIDENCE,
        "coco_prediction": COCO_PREDICTION,
        "difference": differences,
        "night_ranking": verdict,
    }


def save_measured(measured: Mapping[str, tuple[float, NDArray[np.float64]]], path: Path) -> None:
    keys = sorted(measured)
    np.savez(
        path,
        keys=np.array(keys),
        values=np.array([measured[k][0] for k in keys], dtype=np.float64),
        samples=np.stack([measured[k][1] for k in keys]),
    )


def load_measured(path: Path) -> dict[str, tuple[float, NDArray[np.float64]]]:
    with np.load(path) as stored:
        return {
            str(key): (float(value), np.asarray(samples, dtype=np.float64))
            for key, value, samples in zip(
                stored["keys"], stored["values"], stored["samples"], strict=True
            )
        }


def weights_sha256(weights: Mapping[str, NDArray[np.int64]]) -> str:
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(weights[key]).tobytes())
    return digest.hexdigest()


def main(
    detector: Annotated[str, typer.Option(help="Detector as <adapter>:<model>.")],
    device: str = "auto",
    data_dir: Path = Path("data/bdd100k"),
    weights_dir: Path = Path("weights"),
    output_dir: Path = Path("results/bdd100k_real_conditions"),
) -> None:
    labels = bdd100k.ensure_archive(bdd100k.LABELS, data_dir / "archives")
    frames = [f for f in bdd100k.read_frames(labels) if f.group is not None]
    ids = bdd100k.image_ids(frames)
    names = {image_id: name for name, image_id in ids.items()}
    archive = bdd100k.ensure_archive(bdd100k.IMAGES, data_dir / "archives")
    image_directory = data_dir / "images" / "val"
    bdd100k.extract_images(archive, ids, image_directory)
    annotations = data_dir / "derived" / "annotations.json"
    annotations.parent.mkdir(parents=True, exist_ok=True)
    annotations.write_text(json.dumps(bdd100k.to_coco(frames, ids)), encoding="utf-8")

    sets = image_sets(frames, ids)
    model = load_detector(detector, device, weights_dir)
    directory = output_dir / detector.replace(":", "_")
    reference = sets[f"{bdd100k.REFERENCE}/all"]
    detections = {
        name: detect(
            model,
            sorted(ids.values()) if name == "real" else reference,
            source,
            directory / "predictions" / f"{name}.npz",
        )
        for name, source in sources(image_directory, names).items()
    }
    weights = set_weights(sets)
    measured = measure(CocoEvaluator(annotations), detections, sets, weights)
    save_measured(measured, directory / SAMPLES_FILE)
    result = {
        "tool_version": __version__,
        "labels_sha256": bdd100k.LABELS.sha256,
        "images_sha256": bdd100k.IMAGES.sha256,
        "detector": detector,
        "library_version": model.info.library_version,
        "device": model.info.device,
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "weights_sha256": weights_sha256(weights),
        **summarise(measured, sets),
    }
    (directory / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(result, indent=2))
    runs = sorted(d for d in output_dir.iterdir() if (d / RESULT_FILE).is_file())
    if len(runs) == 2:
        first, second = sorted(runs, key=lambda d: not d.name.startswith("ultralytics"))
        comparison = compare(first, second)
        (output_dir / COMPARISON_FILE).write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        typer.echo(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    typer.run(main)
