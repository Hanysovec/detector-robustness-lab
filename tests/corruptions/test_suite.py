import subprocess
import sys

import numpy as np
import pytest
from numpy.random import mtrand
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.suite import (
    CORRUPTION_NAMES,
    SEVERITIES,
    CorruptionError,
    corrupt,
)

VARIABLE_PATTERNS = ("motion_blur", "fog")

NOISE_SCRIPT = """
import numpy as np
from detector_robustness_lab.corruptions.suite import corrupt
image = np.full((2, 2, 3), 128, dtype=np.uint8)
print(corrupt(image, "gaussian_noise", 1, seed=0, image_id=9).ravel().tolist())
"""


@pytest.fixture(scope="module")
def scene() -> NDArray[np.uint8]:
    rows, columns = np.mgrid[0:96, 0:128].astype(np.float64)
    image = np.stack([40 + columns, 30 + 1.5 * rows, 150 - 0.5 * (rows + columns)], axis=2)
    image[20:60, 30:70] = (180, 60, 40)
    image[(rows - 60) ** 2 + (columns - 95) ** 2 < 400] = (30, 90, 170)
    image[70:90:4, 10:60] = (15, 15, 20)
    texture = np.random.default_rng(0).normal(0, 6, image.shape)
    return np.rint(np.clip(image + texture, 0, 255)).astype(np.uint8)


def test_names_and_severities_are_fixed() -> None:
    assert CORRUPTION_NAMES == (
        "gaussian_noise",
        "gaussian_blur",
        "motion_blur",
        "brightness",
        "darkness",
        "low_light",
        "fog",
        "jpeg_compression",
    )
    assert SEVERITIES == (1, 2, 3, 4, 5)


@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("name", CORRUPTION_NAMES)
def test_output_matches_input_format_and_input_is_kept(
    scene: NDArray[np.uint8], name: str, severity: int
) -> None:
    image = scene[:75, :101].copy()
    before = image.copy()

    result = corrupt(image, name, severity, seed=0, image_id=1)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.flags.writeable
    assert not np.shares_memory(result, image)
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("name", [n for n in CORRUPTION_NAMES if n not in VARIABLE_PATTERNS])
def test_distortion_grows_with_severity(scene: NDArray[np.uint8], name: str) -> None:
    errors = [
        np.mean((corrupt(scene, name, s, seed=0, image_id=1) - scene.astype(np.float64)) ** 2)
        for s in SEVERITIES
    ]

    assert errors[0] > 0
    assert np.all(np.diff(errors) > 0)


@pytest.mark.parametrize("name", VARIABLE_PATTERNS)
def test_distortion_of_variable_patterns_grows_on_average(
    scene: NDArray[np.uint8], name: str
) -> None:
    clean = scene.astype(np.float64)
    errors = [
        np.mean([(corrupt(scene, name, s, seed=0, image_id=i) - clean) ** 2 for i in range(200)])
        for s in SEVERITIES
    ]

    assert errors[0] > 0
    assert np.all(np.diff(errors) > 0)


def test_results_do_not_depend_on_processing_order(scene: NDArray[np.uint8]) -> None:
    jobs = [(name, s, i) for name in CORRUPTION_NAMES for s in (1, 5) for i in (1, 2)]

    forward = {(n, s, i): corrupt(scene, n, s, seed=0, image_id=i) for n, s, i in jobs}
    backward = {(n, s, i): corrupt(scene, n, s, seed=0, image_id=i) for n, s, i in reversed(jobs)}

    for job in jobs:
        np.testing.assert_array_equal(forward[job], backward[job])


def test_noise_depends_on_seed_image_and_severity() -> None:
    grey = np.full((32, 32, 3), 128, dtype=np.uint8)

    def noise(severity: int, seed: int, image_id: int) -> NDArray[np.float64]:
        result = corrupt(grey, "gaussian_noise", severity, seed=seed, image_id=image_id)
        return result.astype(np.float64).ravel()

    reference = noise(1, seed=0, image_id=1)

    for severity, seed, image_id in [(1, 1, 1), (1, 0, 2), (2, 0, 1), (1, 1, 0)]:
        other = noise(severity, seed, image_id)
        assert abs(np.corrcoef(reference, other)[0, 1]) < 0.1


def test_noise_is_stable_across_releases() -> None:
    image = np.full((2, 2, 3), 128, dtype=np.uint8)

    result = corrupt(image, "gaussian_noise", 1, seed=0, image_id=9)

    assert result.ravel().tolist() == [113, 114, 144, 116, 171, 117, 119, 116, 127, 147, 145, 121]


def test_noise_is_the_same_in_another_process() -> None:
    image = np.full((2, 2, 3), 128, dtype=np.uint8)
    expected = corrupt(image, "gaussian_noise", 1, seed=0, image_id=9).ravel().tolist()

    output = subprocess.run(
        [sys.executable, "-c", NOISE_SCRIPT], capture_output=True, text=True, check=True
    ).stdout

    assert output.strip() == str(expected)


@pytest.mark.parametrize("name", CORRUPTION_NAMES)
def test_global_random_state_is_neither_used_nor_changed(
    scene: NDArray[np.uint8], name: str
) -> None:
    before = mtrand.get_state(legacy=False)
    first = corrupt(scene, name, 3, seed=0, image_id=1)
    after = mtrand.get_state(legacy=False)
    mtrand.random_sample()
    second = corrupt(scene, name, 3, seed=0, image_id=1)

    np.testing.assert_equal(after, before)
    np.testing.assert_array_equal(first, second)


def test_unknown_name_is_rejected(scene: NDArray[np.uint8]) -> None:
    with pytest.raises(CorruptionError, match=r"unknown corruption 'snow'.*gaussian_noise"):
        corrupt(scene, "snow", 1, seed=0, image_id=1)


@pytest.mark.parametrize("severity", [-1, 0, 6])
def test_unknown_severity_is_rejected(scene: NDArray[np.uint8], severity: int) -> None:
    with pytest.raises(CorruptionError, match=f"unknown severity {severity}"):
        corrupt(scene, "brightness", severity, seed=0, image_id=1)


@pytest.mark.parametrize("shape", [(4, 4), (4, 4, 1), (4, 4, 4), (1, 4, 4, 3)])
def test_unexpected_shape_is_rejected(shape: tuple[int, ...]) -> None:
    with pytest.raises(CorruptionError, match="expected an RGB uint8 image"):
        corrupt(np.zeros(shape, dtype=np.uint8), "brightness", 1, seed=0, image_id=1)
