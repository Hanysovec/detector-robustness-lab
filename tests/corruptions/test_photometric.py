import colorsys

import numpy as np
import pytest

from detector_robustness_lab.corruptions.suite import SEVERITIES, corrupt


@pytest.mark.parametrize("severity", SEVERITIES)
def test_brightness_matches_colorsys(severity: int) -> None:
    levels = (0, 1, 2, 60, 128, 200, 254, 255)
    pixels = [(r, g, b) for r in levels for g in levels for b in levels]
    expected = []
    for r, g, b in pixels:
        hue, saturation, value = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        shifted = min(value + severity / 10, 1)
        expected.append([255 * c for c in colorsys.hsv_to_rgb(hue, saturation, shifted)])
    image = np.array([pixels], dtype=np.uint8)

    result = corrupt(image, "brightness", severity, seed=0, image_id=1)

    assert np.abs(result[0] - np.array(expected)).max() <= 0.5 + 1e-6


@pytest.mark.parametrize(
    ("pixel", "expected"),
    [
        ((0, 0, 0), (51, 51, 51)),
        ((100, 100, 100), (151, 151, 151)),
        ((102, 52, 0), (153, 78, 0)),
        ((255, 0, 0), (255, 0, 0)),
        ((240, 80, 0), (255, 85, 0)),
        ((255, 255, 255), (255, 255, 255)),
    ],
)
def test_brightness_of_known_pixels(
    pixel: tuple[int, int, int], expected: tuple[int, int, int]
) -> None:
    image = np.array([[pixel]], dtype=np.uint8)

    result = corrupt(image, "brightness", 2, seed=0, image_id=1)

    assert tuple(result[0, 0].tolist()) == expected
