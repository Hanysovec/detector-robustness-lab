from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from detector_robustness_lab.types import Detections, DetectorInfo
from detector_robustness_lab.validation import resolution


def test_reduce_brings_the_longer_side_to_the_reference() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)

    assert resolution.reduce(image).shape == (360, 640, 3)
    assert resolution.reduce(np.zeros((480, 640, 3), dtype=np.uint8)).shape == (480, 640, 3)


def test_reduce_averages_blocks_of_pixels() -> None:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[::2, ::2] = 200

    assert np.all(resolution.reduce(image) == 50)


class _Fixed:
    @property
    def info(self) -> DetectorInfo:
        raise NotImplementedError

    def predict(self, images: Sequence[NDArray[np.uint8]]) -> list[Detections]:
        return [
            Detections(
                boxes_xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
                scores=np.array([0.5], dtype=np.float32),
                category_ids=np.array([1], dtype=np.int64),
            )
            for _ in images
        ]


def test_enlarged_detector_scales_boxes_only() -> None:
    found = resolution.EnlargedDetector(_Fixed(), 2.0).predict([np.zeros((2, 2, 3), np.uint8)])

    assert found[0].boxes_xyxy.tolist() == [[2, 4, 6, 8]]
    assert found[0].scores.tolist() == [0.5]


@pytest.mark.parametrize(
    ("bounds", "verdict"),
    [
        ([(-0.01, 0.02), (-0.02, 0.01)], "holds"),
        ([(-0.01, 0.02), (-0.05, 0.01)], "unclear"),
        ([(-0.01, 0.02), (0.001, 0.02)], "fails"),
        ([(-0.03, -0.001)], "fails"),
    ],
)
def test_equivalence_verdict(bounds: list[tuple[float, float]], verdict: str) -> None:
    differences = [{"value": (low + high) / 2, "low": low, "high": high} for low, high in bounds]

    assert resolution.equivalence(differences) == verdict


@pytest.mark.parametrize("name", resolution.PIXEL_CORRUPTIONS)
def test_pixel_ratio_is_close_to_one_on_a_smooth_scene(name: str) -> None:
    rng = np.random.default_rng(0)
    scene = np.kron(
        rng.integers(40, 216, (45, 80, 3), dtype=np.uint8), np.ones((16, 16, 1), np.uint8)
    )

    assert resolution.pixel_ratio(scene, name, 2, image_id=1) == pytest.approx(1.0, abs=0.1)


def test_low_light_baseline_is_darkness_at_the_same_severity() -> None:
    image = np.full((4, 4, 3), 200, dtype=np.uint8)

    assert np.all(resolution.baseline(image, "low_light", 3) == 76)
    assert resolution.baseline(image, "gaussian_noise", 3) is image
