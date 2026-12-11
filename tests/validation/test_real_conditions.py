import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from detector_robustness_lab.datasets.categories import COCO_CATEGORIES
from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.validation import bdd100k
from detector_robustness_lab.validation.real_conditions import (
    RESULT_FILE,
    SAMPLES_FILE,
    compare,
    image_sets,
    retained,
    save_measured,
    set_weights,
)


def _label(
    name: str, time_of_day: str, weather: str, scene: str, categories: list[str]
) -> dict[str, object]:
    objects: list[dict[str, object]] = [
        {"category": c, "box2d": {"x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 100.0}}
        for c in categories
    ]
    objects.append({"category": "drivable area", "poly2d": []})
    return {
        "name": name,
        "attributes": {"timeofday": time_of_day, "weather": weather, "scene": scene},
        "frames": [{"timestamp": 10000, "objects": objects}],
    }


LABELS = [
    _label("b", "daytime", "clear", "city street", ["car", "rider", "traffic sign"]),
    _label("a", "night", "clear", "highway", ["person", "train", "motor"]),
    _label("c", "daytime", "rainy", "city street", ["bike", "bus", "truck"]),
    _label("d", "daytime", "overcast", "city street", ["car"]),
    _label("e", "daytime", "clear", "highway", ["traffic light"]),
]


def test_categories_map_to_the_intended_coco_classes() -> None:
    names = {k: COCO_CATEGORIES[v] for k, v in bdd100k.COCO_CATEGORY_IDS.items()}

    assert names == {
        "person": "person",
        "rider": "person",
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "bike": "bicycle",
        "traffic light": "traffic light",
    }


def test_frames_keep_mapped_boxes_only() -> None:
    day = bdd100k.parse_frame(LABELS[0])
    night = bdd100k.parse_frame(LABELS[1])

    assert [box[0] for box in day.boxes] == [3, 1]
    assert day.boxes[0][1:] == (10.0, 20.0, 40.0, 80.0)
    assert [box[0] for box in night.boxes] == [1]


def test_frames_fall_into_the_planned_groups() -> None:
    groups = [bdd100k.parse_frame(label).group for label in LABELS]

    assert groups == ["clear_day", "night", "rain", None, "clear_day"]


def test_labels_are_read_from_the_validation_split(tmp_path: Path) -> None:
    archive = tmp_path / "labels.zip"
    with zipfile.ZipFile(archive, "w") as target:
        for label in LABELS:
            target.writestr(f"100k/val/{label['name']}.json", json.dumps(label))
        target.writestr("100k/train/x.json", json.dumps(LABELS[0]))

    frames = bdd100k.read_frames(archive)

    assert [f.name for f in frames] == ["a", "b", "c", "d", "e"]


def test_missing_images_are_reported(tmp_path: Path) -> None:
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("100k/val/a.jpg", b"a")

    bdd100k.extract_images(archive, ["a"], tmp_path / "images")
    with pytest.raises(DatasetError, match="lacks 1 images"):
        bdd100k.extract_images(archive, ["a", "b"], tmp_path / "images")

    assert (tmp_path / "images" / "a.jpg").read_bytes() == b"a"


def test_coco_annotations_use_stable_integer_ids() -> None:
    frames = [bdd100k.parse_frame(label) for label in LABELS]
    ids = bdd100k.image_ids(frames)
    coco = bdd100k.to_coco(frames, ids)

    assert ids == {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
    assert [image["id"] for image in coco["images"]] == [1, 2, 3, 4, 5]
    assert [a["image_id"] for a in coco["annotations"]] == [1, 2, 2, 3, 3, 3, 4, 5]
    assert {a["iscrowd"] for a in coco["annotations"]} == {0}


def test_image_sets_split_by_group_and_scene() -> None:
    frames = [bdd100k.parse_frame(label) for label in LABELS]
    sets = image_sets(frames, bdd100k.image_ids(frames))

    assert sets["clear_day/all"] == [2, 5]
    assert sets["clear_day/city"] == [2]
    assert sets["night/all"] == [1]
    assert sets["night/city"] == []
    assert sets["snow/all"] == []


def test_each_image_set_gets_its_own_bootstrap_samples() -> None:
    weights = set_weights({"a/all": [1, 2, 3], "b/all": [4, 5, 6]})

    assert weights["a/all"].shape == (1000, 3)
    assert not np.array_equal(weights["a/all"], weights["b/all"])
    assert np.array_equal(weights["a/all"], set_weights({"a/all": [7, 8, 9]})["a/all"])


def test_retained_divides_by_the_reference_of_the_same_scope() -> None:
    measured = {
        "clear_day/all": (0.5, np.array([0.4, 0.5])),
        "clear_day/city": (0.25, np.array([0.2, 0.25])),
        "night/all": (0.25, np.array([0.2, 0.1])),
        "low_light_3/city": (0.2, np.array([0.1, 0.2])),
    }

    shares = retained(measured)

    assert set(shares) == {"night/all", "low_light_3/city"}
    assert shares["night/all"][0] == 0.5
    assert shares["night/all"][1].tolist() == [0.5, 0.2]
    assert shares["low_light_3/city"][1].tolist() == [0.5, 0.8]


def _run(directory: Path, night: float, weights: str = "same") -> Path:
    directory.mkdir()
    rng = np.random.default_rng(0)
    spread = rng.normal(0, 0.005, 200)
    measured = {
        "clear_day/all": (0.5, 0.5 + spread),
        "night/all": (0.5 * night, 0.5 * night + spread),
    }
    save_measured(measured, directory / SAMPLES_FILE)
    result = {"detector": directory.name, "weights_sha256": weights}
    (directory / RESULT_FILE).write_text(json.dumps(result))
    return directory


@pytest.mark.parametrize(
    ("first", "second", "verdict"),
    [(0.8, 0.7, "confirmed"), (0.7, 0.8, "contradicted"), (0.75, 0.75, "unclear")],
)
def test_night_ranking_follows_the_paired_interval(
    tmp_path: Path, first: float, second: float, verdict: str
) -> None:
    comparison = compare(_run(tmp_path / "a", first), _run(tmp_path / "b", second))

    assert comparison["night_ranking"] == verdict
    assert comparison["difference"]["night/all"]["value"] == pytest.approx(first - second)


def test_runs_with_different_samples_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="different bootstrap samples"):
        compare(_run(tmp_path / "a", 0.8), _run(tmp_path / "b", 0.7, weights="other"))
