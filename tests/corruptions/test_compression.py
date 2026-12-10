from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from detector_robustness_lab.corruptions.suite import corrupt


@pytest.mark.parametrize(("severity", "quality"), [(1, 25), (2, 18), (3, 15), (4, 10), (5, 7)])
def test_jpeg_matches_pillow_defaults_at_the_specified_quality(severity: int, quality: int) -> None:
    image = np.random.default_rng(0).integers(0, 256, (33, 47, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)

    result = corrupt(image, "jpeg_compression", severity, seed=0, image_id=1)

    np.testing.assert_array_equal(result, np.array(Image.open(buffer)))


def test_jpeg_keeps_channel_order() -> None:
    image = np.full((16, 16, 3), (200, 80, 20), dtype=np.uint8)

    result = corrupt(image, "jpeg_compression", 1, seed=0, image_id=1)

    assert np.abs(result.astype(np.int64) - image).max() <= 15
