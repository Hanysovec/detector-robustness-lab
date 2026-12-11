import io
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from numpy.typing import NDArray
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rich.progress import track

from detector_robustness_lab import __version__
from detector_robustness_lab.adapters.registry import load_detector
from detector_robustness_lab.corruptions.low_light import capture
from detector_robustness_lab.corruptions.photometric import underexpose
from detector_robustness_lab.corruptions.pixels import MAX_LEVEL, srgb_decode
from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt
from detector_robustness_lab.datasets.images import load_rgb
from detector_robustness_lab.robustness.cache import load_detections, save_detections
from detector_robustness_lab.types import Detections, Detector
from detector_robustness_lab.validation import lis

SIZE = (640, 427)
SEED = 0
BOOTSTRAP_SAMPLES = 200
CONFIDENCE = 0.95
EXPOSURE_LEVELS = (0.05, 0.8)

ImageSource = Callable[[int], NDArray[np.uint8]]


@dataclass(frozen=True, slots=True)
class Scenes:
    directory: Path
    annotations: Path
    image_ids: tuple[int, ...]
    ratios: dict[int, int]
    measured_ratios: dict[int, float]

    def normal(self, image_id: int) -> NDArray[np.uint8]:
        return load_rgb(self.directory / "normal" / f"{image_id}.png")

    def dark(self, image_id: int) -> NDArray[np.uint8]:
        return load_rgb(self.directory / "dark" / f"{image_id}.png")


def prepare(source: Path) -> Scenes:
    directory = source / f"derived_{SIZE[0]}"
    content = json.loads((source / lis.ANNOTATIONS).read_bytes())
    image_ids = tuple(sorted(image["id"] for image in content["images"]))
    for folder, originals, suffix, offset in (
        ("normal", lis.NORMAL_IMAGES, "png", 0),
        ("dark", lis.DARK_IMAGES, "JPG", 1),
    ):
        (directory / folder).mkdir(parents=True, exist_ok=True)
        for image_id in track(image_ids, description=f"resize {folder}"):
            target = directory / folder / f"{image_id}.png"
            if not target.is_file():
                with Image.open(source / originals / f"{image_id + offset}.{suffix}") as image:
                    resized = image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
                partial_path = target.with_suffix(".partial")
                resized.save(partial_path, format="PNG")
                partial_path.replace(target)
    annotations = directory / "annotations.json"
    annotations.write_text(json.dumps(to_coco(content, SIZE)), encoding="utf-8")
    ratios = {
        image["id"]: ratio
        for ratio in lis.EXPOSURE_RATIOS
        for image in json.loads((source / lis.ratio_annotations(ratio)).read_bytes())["images"]
    }
    scenes = Scenes(directory, annotations, image_ids, ratios, {})
    for image_id in track(image_ids, description="measure exposure"):
        scenes.measured_ratios[image_id] = measure_ratio(
            scenes.normal(image_id), scenes.dark(image_id), ratios[image_id]
        )
    return scenes


def to_coco(content: Mapping[str, Any], size: tuple[int, int]) -> dict[str, Any]:
    scales = {
        image["id"]: (size[0] / image["width"], size[1] / image["height"])
        for image in content["images"]
    }
    annotations = []
    for annotation in content["annotations"]:
        across, down = scales[annotation["image_id"]]
        x, y, width, height = annotation["bbox"]
        box = [x * across, y * down, width * across, height * down]
        annotations.append(
            {
                "id": annotation["id"],
                "image_id": annotation["image_id"],
                "category_id": lis.COCO_CATEGORY_IDS[annotation["category_id"]],
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            }
        )
    return {
        "images": [{"id": i, "width": size[0], "height": size[1]} for i in sorted(scales)],
        "annotations": annotations,
        "categories": [{"id": i} for i in lis.COCO_CATEGORY_IDS.values()],
    }


def measure_ratio(normal: NDArray[np.uint8], dark: NDArray[np.uint8], nominal: int) -> float:
    reference = srgb_decode(normal / MAX_LEVEL)
    low, high = EXPOSURE_LEVELS
    usable = (reference > low) & (reference < high)
    remaining = float(np.sum(srgb_decode(dark / MAX_LEVEL)[usable]))
    if remaining == 0:
        return float(nominal)
    return float(np.sum(reference[usable])) / remaining


def conditions(scenes: Scenes) -> dict[str, ImageSource]:
    def rng(image_id: int) -> np.random.Generator:
        return np.random.default_rng([SEED, image_id])

    def exposure(image_id: int) -> NDArray[np.uint8]:
        return underexpose(scenes.normal(image_id), np.log2(scenes.ratios[image_id]))

    def noise(image_id: int) -> NDArray[np.uint8]:
        stops = np.log2(scenes.ratios[image_id])
        return capture(scenes.normal(image_id), stops, 0, rng(image_id))

    def matched_exposure(image_id: int) -> NDArray[np.uint8]:
        return underexpose(scenes.normal(image_id), np.log2(scenes.measured_ratios[image_id]))

    def matched_noise(image_id: int) -> NDArray[np.uint8]:
        stops = np.log2(scenes.ratios[image_id])
        correction = stops - np.log2(scenes.measured_ratios[image_id])
        return capture(scenes.normal(image_id), stops, correction, rng(image_id))

    def standard(image_id: int, severity: int) -> NDArray[np.uint8]:
        return corrupt(scenes.normal(image_id), "low_light", severity, seed=SEED, image_id=image_id)

    return {
        "normal": scenes.normal,
        "real_dark": scenes.dark,
        "exposure": exposure,
        "noise": noise,
        "matched_exposure": matched_exposure,
        "matched_noise": matched_noise,
        **{f"low_light_{s}": partial(standard, severity=s) for s in SEVERITIES},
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


class ResamplingEvaluator:
    def __init__(self, annotations: Path, detections: Mapping[int, Detections]) -> None:
        with redirect_stdout(io.StringIO()):
            truth = COCO(str(annotations))
            results = [
                {
                    "image_id": image_id,
                    "category_id": int(category),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                }
                for image_id, found in detections.items()
                for (x1, y1, x2, y2), score, category in zip(
                    found.boxes_xyxy, found.scores, found.category_ids, strict=True
                )
            ]
            self._evaluation = COCOeval(truth, truth.loadRes(results), "bbox")
            self._evaluation.params.areaRng = self._evaluation.params.areaRng[:1]
            self._evaluation.params.areaRngLbl = self._evaluation.params.areaRngLbl[:1]
            self._evaluation.evaluate()
        self.image_ids = [int(i) for i in self._evaluation.params.imgIds]
        categories = len(self._evaluation.params.catIds)
        matches = np.empty(len(self._evaluation.evalImgs), dtype=object)
        matches[:] = self._evaluation.evalImgs
        self._matches = matches.reshape(categories, len(self.image_ids))

    def mean_average_precision(self, positions: NDArray[np.intp]) -> float:
        evaluation = self._evaluation
        sample = list(range(len(positions)))
        evaluation.evalImgs = self._matches[:, positions].ravel().tolist()
        evaluation.params.imgIds = sample
        evaluation._paramsEval.imgIds = sample
        with redirect_stdout(io.StringIO()):
            evaluation.accumulate()
        precision = evaluation.eval["precision"][:, :, :, 0, -1]
        return float(np.mean(precision[precision > -1]))


def summarise(
    evaluators: Mapping[str, ResamplingEvaluator], ratios: Mapping[int, int]
) -> dict[str, Any]:
    image_ids = evaluators["normal"].image_ids
    everything = np.arange(len(image_ids))
    image_ratios = np.array([ratios[i] for i in image_ids])
    rng = np.random.default_rng(SEED)
    samples = [
        _retained(evaluators, rng.choice(everything, len(everything)))
        for _ in track(range(BOOTSTRAP_SAMPLES), description="bootstrap")
    ]
    names = [name for name in evaluators if name != "normal"]
    retained = _retained(evaluators, everything)
    tail = 100 * (1 - CONFIDENCE) / 2

    def interval(values: Sequence[float]) -> list[float]:
        return [float(v) for v in np.percentile(values, [tail, 100 - tail])]

    return {
        "map": {
            name: evaluator.mean_average_precision(everything)
            for name, evaluator in evaluators.items()
        },
        "retained": retained,
        "retained_interval": {n: interval([s[n] for s in samples]) for n in names},
        "difference_to_real": {n: retained[n] - retained["real_dark"] for n in names},
        "difference_to_real_interval": {
            n: interval([s[n] - s["real_dark"] for s in samples]) for n in names
        },
        "by_ratio": {
            str(ratio): {
                "images": int(np.sum(image_ratios == ratio)),
                "normal_map": evaluators["normal"].mean_average_precision(
                    np.flatnonzero(image_ratios == ratio)
                ),
                "retained": _retained(evaluators, np.flatnonzero(image_ratios == ratio)),
            }
            for ratio in lis.EXPOSURE_RATIOS
        },
    }


def _retained(
    evaluators: Mapping[str, ResamplingEvaluator], positions: NDArray[np.intp]
) -> dict[str, float]:
    reference = evaluators["normal"].mean_average_precision(positions)
    return {
        name: evaluator.mean_average_precision(positions) / reference
        for name, evaluator in evaluators.items()
        if name != "normal"
    }


def main(
    detector: Annotated[str, typer.Option(help="Detector as <adapter>:<model>.")],
    device: str = "auto",
    data_dir: Path = Path("data/lis"),
    weights_dir: Path = Path("weights"),
    output_dir: Path = Path("results/lis_low_light"),
) -> None:
    lis.download(data_dir)
    scenes = prepare(data_dir)
    model = load_detector(detector, device, weights_dir)
    directory = output_dir / detector.replace(":", "_")
    evaluators = {
        name: ResamplingEvaluator(
            scenes.annotations,
            detect(model, scenes.image_ids, source, directory / "predictions" / f"{name}.npz"),
        )
        for name, source in conditions(scenes).items()
    }
    result = {
        "tool_version": __version__,
        "dataset_revision": lis.REVISION,
        "detector": detector,
        "library_version": model.info.library_version,
        "device": model.info.device,
        "images": len(scenes.image_ids),
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "median_measured_ratio": {
            str(ratio): float(
                np.median(
                    [v for i, v in scenes.measured_ratios.items() if scenes.ratios[i] == ratio]
                )
            )
            for ratio in lis.EXPOSURE_RATIOS
        },
        **summarise(evaluators, scenes.ratios),
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    typer.run(main)
