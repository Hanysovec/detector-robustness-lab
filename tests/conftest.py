import json
from pathlib import Path

import pytest

TINY_IMAGE_IDS = (9, 25, 30, 34, 42, 61)


@pytest.fixture
def tiny_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    annotations = data_dir / "annotations" / "instances_val2017.json"
    annotations.parent.mkdir(parents=True)
    images = [{"id": i, "file_name": f"{i:012d}.jpg", "license": 4} for i in TINY_IMAGE_IDS]
    annotations.write_text(json.dumps({"images": images, "annotations": [], "categories": []}))
    return data_dir
