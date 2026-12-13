import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from numpy.typing import NDArray
from PIL import Image

from detector_robustness_lab import __version__
from detector_robustness_lab.adapters.registry import load_detector
from detector_robustness_lab.corruptions.photometric import darkness
from detector_robustness_lab.corruptions.pixels import REFERENCE_SIDE, size_scale
from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt
from detector_robustness_lab.datasets.images import load_rgb
from detector_robustness_lab.evaluation.coco_eval import CocoEvaluator
from detector_robustness_lab.types import Detections, Detector, DetectorInfo
from detector_robustness_lab.validation import bdd100k
from detector_robustness_lab.validation.real_conditions import (
    SEED,
    ImageSource,
    describe,
    detect,
    image_sets,
    set_weights,
)

PIXEL_IMAGES = 100
PIXEL_CORRUPTIONS = ("gaussian_noise", "low_light", "gaussian_blur", "motion_blur")
PIXEL_RANGE = (0.9, 1.1)
PIXEL_SEVERITIES = (1, 2, 3)
EQUIVALENCE_MARGIN = 0.03
CORRUPTION = "low_light"
REFERENCE_KEY = f"{bdd100k.REFERENCE}/all"
NIGHT_KEY = "night/all"
RESULT_FILE = "result.json"
COMPARISON_FILE = "comparison.json"
PIXELS_FILE = "pixels.json"

app = typer.Typer(add_completion=False)


def reduce(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    scale = size_scale(image)
    height, width = image.shape[:2]
    size = (round(width / scale), round(height / scale))
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX))


def enlarge(detections: Detections, factor: float) -> Detections:
    return Detections(
        boxes_xyxy=(detections.boxes_xyxy * factor).astype(np.float32),
        scores=detections.scores,
        category_ids=detections.category_ids,
    )


class EnlargedDetector:
    def __init__(self, detector: Detector, factor: float) -> None:
        self.detector = detector
        self.factor = factor

    @property
    def info(self) -> DetectorInfo:
        return self.detector.info

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        return [enlarge(d, self.factor) for d in self.detector.predict(images)]


def baseline(image: NDArray[np.uint8], name: str, severity: int) -> NDArray[np.uint8]:
    if name == "low_light":
        return darkness(image, severity, np.random.default_rng(SEED))
    return image


def change(corrupted: NDArray[np.uint8], reference: NDArray[np.uint8]) -> float:
    difference = corrupted.astype(np.float64) - reference.astype(np.float64)
    return float(np.sqrt(np.mean(difference**2)))


def pixel_ratio(image: NDArray[np.uint8], name: str, severity: int, image_id: int) -> float:
    small = reduce(image)
    reference = baseline(small, name, severity)
    after = reduce(corrupt(image, name, severity, seed=SEED, image_id=image_id))
    before = corrupt(small, name, severity, seed=SEED, image_id=image_id)
    return change(after, reference) / change(before, reference)


def pixel_check(images: Mapping[int, NDArray[np.uint8]]) -> dict[str, Any]:
    medians = {
        f"{name}_{severity}": float(
            np.median([pixel_ratio(image, name, severity, i) for i, image in images.items()])
        )
        for name in PIXEL_CORRUPTIONS
        for severity in SEVERITIES
    }
    low, high = PIXEL_RANGE
    holds = all(
        low <= medians[f"{name}_{severity}"] <= high
        for name in PIXEL_CORRUPTIONS
        for severity in PIXEL_SEVERITIES
    )
    return {"images": len(images), "median_ratio": medians, "criterion_1_holds": holds}


def equivalence(differences: Sequence[Mapping[str, float]]) -> str:
    if any(d["low"] > 0 or d["high"] < 0 for d in differences):
        return "fails"
    if all(
        d["low"] >= -EQUIVALENCE_MARGIN and d["high"] <= EQUIVALENCE_MARGIN for d in differences
    ):
        return "holds"
    return "unclear"


def kept(
    evaluator: CocoEvaluator,
    clean: Mapping[int, Detections],
    corrupted: Mapping[int, Detections],
    ids: Sequence[int],
    weights: NDArray[np.int64],
) -> tuple[float, NDArray[np.float64]]:
    clean_metrics, clean_samples = evaluator.evaluate_resampled({i: clean[i] for i in ids}, weights)
    metrics, samples = evaluator.evaluate_resampled({i: corrupted[i] for i in ids}, weights)
    return metrics.map / clean_metrics.map, samples / clean_samples


def save_shares(shares: Mapping[str, tuple[float, NDArray[np.float64]]], path: Path) -> None:
    keys = sorted(shares)
    np.savez(
        path,
        keys=np.array(keys),
        values=np.array([shares[k][0] for k in keys], dtype=np.float64),
        samples=np.stack([shares[k][1] for k in keys]),
    )


def load_shares(path: Path) -> dict[str, tuple[float, NDArray[np.float64]]]:
    with np.load(path) as stored:
        return {
            str(key): (float(value), np.asarray(samples, dtype=np.float64))
            for key, value, samples in zip(
                stored["keys"], stored["values"], stored["samples"], strict=True
            )
        }


def compare(first: Path, second: Path) -> dict[str, Any]:
    shares = [load_shares(d / "samples.npz") for d in (first, second)]
    return {
        "first": first.name,
        "second": second.name,
        "difference": {
            key: describe(
                shares[0][key][0] - shares[1][key][0], shares[0][key][1] - shares[1][key][1]
            )
            for key in sorted(shares[0])
            if key.startswith(f"{CORRUPTION}_") or key == "night"
        },
    }


def prepare(data_dir: Path) -> tuple[list[bdd100k.Frame], dict[str, int], Path, Path]:
    labels = bdd100k.ensure_archive(bdd100k.LABELS, data_dir / "archives")
    frames = [f for f in bdd100k.read_frames(labels) if f.group is not None]
    ids = bdd100k.image_ids(frames)
    archive = bdd100k.ensure_archive(bdd100k.IMAGES, data_dir / "archives")
    image_directory = data_dir / "images" / "val"
    bdd100k.extract_images(archive, ids, image_directory)
    annotations = data_dir / "derived" / "annotations.json"
    annotations.parent.mkdir(parents=True, exist_ok=True)
    annotations.write_text(json.dumps(bdd100k.to_coco(frames, ids)), encoding="utf-8")
    return frames, ids, image_directory, annotations


@app.command()
def pixels(
    data_dir: Path = Path("data/bdd100k"),
    output_dir: Path = Path("results/bdd100k_resolution"),
) -> None:
    frames, ids, image_directory, _ = prepare(data_dir)
    names = {image_id: name for name, image_id in ids.items()}
    chosen = image_sets(frames, ids)[REFERENCE_KEY][:PIXEL_IMAGES]
    images = {i: load_rgb(image_directory / f"{names[i]}.jpg") for i in chosen}
    result = {"tool_version": __version__, "reference_side": REFERENCE_SIDE, **pixel_check(images)}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / PIXELS_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(result, indent=2))


@app.command()
def detectors(
    detector: Annotated[str, typer.Option(help="Detector as <adapter>:<model>.")],
    device: str = "auto",
    data_dir: Path = Path("data/bdd100k"),
    weights_dir: Path = Path("weights"),
    real_dir: Path = Path("results/bdd100k_real_conditions"),
    output_dir: Path = Path("results/bdd100k_resolution"),
) -> None:
    frames, ids, image_directory, annotations = prepare(data_dir)
    names = {image_id: name for name, image_id in ids.items()}
    sets = image_sets(frames, ids)
    weights = set_weights(sets)
    reference = sets[REFERENCE_KEY]
    model = load_detector(detector, device, weights_dir)
    label = detector.replace(":", "_")
    directory = output_dir / label
    predictions = directory / "predictions"

    def real(image_id: int) -> NDArray[np.uint8]:
        return load_rgb(image_directory / f"{names[image_id]}.jpg")

    def synthetic(severity: int) -> ImageSource:
        def source(image_id: int) -> NDArray[np.uint8]:
            return corrupt(real(image_id), CORRUPTION, severity, seed=SEED, image_id=image_id)

        return source

    def reduced_real(image_id: int) -> NDArray[np.uint8]:
        return reduce(real(image_id))

    def reduced_synthetic(severity: int) -> ImageSource:
        def source(image_id: int) -> NDArray[np.uint8]:
            small = reduced_real(image_id)
            return corrupt(small, CORRUPTION, severity, seed=SEED, image_id=image_id)

        return source

    clean = detect(model, sorted(ids.values()), real, real_dir / label / "predictions" / "real.npz")
    full = {
        s: detect(model, reference, synthetic(s), predictions / f"{CORRUPTION}_{s}.npz")
        for s in SEVERITIES
    }
    evaluator = CocoEvaluator(annotations)
    shares = {
        f"{CORRUPTION}_{s}": kept(evaluator, clean, full[s], reference, weights[REFERENCE_KEY])
        for s in SEVERITIES
    }
    night_metrics, night_samples = evaluator.evaluate_resampled(
        {i: clean[i] for i in sets[NIGHT_KEY]}, weights[NIGHT_KEY]
    )
    day_metrics, day_samples = evaluator.evaluate_resampled(
        {i: clean[i] for i in reference}, weights[REFERENCE_KEY]
    )
    shares["night"] = (night_metrics.map / day_metrics.map, night_samples / day_samples)
    result: dict[str, Any] = {
        "tool_version": __version__,
        "detector": detector,
        "library_version": model.info.library_version,
        "device": model.info.device,
        "seed": SEED,
        "images": len(reference),
        "retained": {key: describe(*pair) for key, pair in sorted(shares.items())},
    }
    if detector.startswith("ultralytics:"):
        small = EnlargedDetector(model, bdd100k.IMAGE_SIZE[0] / REFERENCE_SIDE)
        clean_small = detect(small, reference, reduced_real, predictions / "reduced_real.npz")
        differences = {}
        for s in SEVERITIES:
            found = detect(small, reference, reduced_synthetic(s), predictions / f"reduced_{s}.npz")
            share = kept(evaluator, clean_small, found, reference, weights[REFERENCE_KEY])
            shares[f"reduced_{s}"] = share
            full_share = shares[f"{CORRUPTION}_{s}"]
            differences[str(s)] = describe(full_share[0] - share[0], full_share[1] - share[1])
        result["reduced_retained"] = {str(s): describe(*shares[f"reduced_{s}"]) for s in SEVERITIES}
        result["full_minus_reduced"] = differences
        result["criterion_2"] = equivalence(list(differences.values()))
    directory.mkdir(parents=True, exist_ok=True)
    save_shares(shares, directory / "samples.npz")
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
    app()
