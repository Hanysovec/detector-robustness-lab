from pathlib import Path

import pytest

from detector_robustness_lab.datasets.coco import load_images
from detector_robustness_lab.datasets.errors import DatasetError


def test_load_images_reads_ids_and_file_names(tiny_data_dir: Path) -> None:
    images = load_images(tiny_data_dir / "annotations/instances_val2017.json")

    assert len(images) == 6
    assert (images[0].id, images[0].file_name) == (9, "000000000009.jpg")


def test_load_images_rejects_other_json(tmp_path: Path) -> None:
    path = tmp_path / "other.json"
    path.write_text("{}")

    with pytest.raises(DatasetError, match="not a COCO annotation file"):
        load_images(path)
