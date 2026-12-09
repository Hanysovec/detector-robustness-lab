from pathlib import Path

import pytest

from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.subset import build_manifest
from detector_robustness_lab.evaluation.baseline import (
    compare_with_published,
    map_tolerance,
    select_images,
)


def test_tolerance_shrinks_with_more_images() -> None:
    assert map_tolerance(5000) == 0.005
    assert map_tolerance(1000) == pytest.approx(0.0474, abs=1e-4)
    assert map_tolerance(100) > map_tolerance(1000)


@pytest.mark.parametrize(("measured", "expected"), [(0.404, True), (0.39, False), (0.42, False)])
def test_comparison_warns_in_both_directions(measured: float, expected: bool) -> None:
    comparison = compare_with_published(measured, 0.405, image_count=5000)

    assert comparison.within_tolerance is expected


def test_select_images_follows_the_manifest(tiny_data_dir: Path) -> None:
    manifest = build_manifest(tiny_data_dir / "annotations/instances_val2017.json", 3, seed=0)

    assert tuple(i.id for i in select_images(tiny_data_dir, manifest)) == manifest.image_ids
    assert len(select_images(tiny_data_dir, None)) == 6


def test_manifest_from_other_annotations_is_rejected(tiny_data_dir: Path) -> None:
    annotations = tiny_data_dir / "annotations/instances_val2017.json"
    manifest = build_manifest(annotations, 3, seed=0)
    annotations.write_text(annotations.read_text() + "\n")

    with pytest.raises(DatasetError, match="not the file the subset manifest"):
        select_images(tiny_data_dir, manifest)
