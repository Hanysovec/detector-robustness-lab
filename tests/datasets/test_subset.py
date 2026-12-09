from pathlib import Path

import pytest
from pydantic import ValidationError

from detector_robustness_lab.datasets.errors import DatasetError
from detector_robustness_lab.datasets.subset import (
    SubsetManifest,
    build_manifest,
    read_manifest,
    select_image_ids,
    write_manifest,
)

COMMITTED_MANIFEST = Path(__file__).parents[2] / "manifests" / "coco_val2017_n1000_seed0.json"


def _manifest(image_ids: tuple[int, ...], size: int) -> SubsetManifest:
    return SubsetManifest(seed=0, size=size, annotations_sha256="0" * 64, image_ids=image_ids)


def test_selection_is_stable_across_releases() -> None:
    assert select_image_ids(range(100), size=5, seed=0) == (15, 44, 46, 87, 99)


def test_selection_ignores_input_order() -> None:
    ids = list(range(100))

    assert select_image_ids(ids, 10, seed=0) == select_image_ids(reversed(ids), 10, seed=0)


def test_selection_depends_on_seed() -> None:
    assert select_image_ids(range(100), 10, seed=0) != select_image_ids(range(100), 10, seed=1)


def test_smaller_subset_is_contained_in_larger_one() -> None:
    small = select_image_ids(range(100), 10, seed=0)
    large = select_image_ids(range(100), 30, seed=0)

    assert set(small) < set(large)


@pytest.mark.parametrize("size", [0, 4])
def test_selection_rejects_impossible_size(size: int) -> None:
    with pytest.raises(DatasetError, match="between 1 and 3"):
        select_image_ids([1, 2, 3], size, seed=0)


@pytest.mark.parametrize(("image_ids", "size"), [((1, 2), 3), ((1, 1), 2)])
def test_manifest_rejects_inconsistent_ids(image_ids: tuple[int, ...], size: int) -> None:
    with pytest.raises(ValidationError):
        _manifest(image_ids, size)


def test_manifest_round_trip(tiny_data_dir: Path, tmp_path: Path) -> None:
    manifest = build_manifest(tiny_data_dir / "annotations/instances_val2017.json", 3, seed=0)
    path = tmp_path / "manifests" / "subset.json"

    assert write_manifest(manifest, path)
    assert read_manifest(path) == manifest
    assert not write_manifest(manifest, path)


def test_existing_manifest_is_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "subset.json"
    write_manifest(_manifest((1, 2), 2), path)
    before = path.read_bytes()

    with pytest.raises(DatasetError, match="different content"):
        write_manifest(_manifest((1, 3), 2), path)

    assert path.read_bytes() == before


def test_committed_manifest_is_valid() -> None:
    manifest = read_manifest(COMMITTED_MANIFEST)

    assert (manifest.size, manifest.seed) == (1000, 0)
