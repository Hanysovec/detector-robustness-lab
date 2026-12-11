import numpy as np
from numpy.typing import NDArray

from detector_robustness_lab.corruptions.pixels import MAX_LEVEL, to_uint8

FOG_STRENGTH_AND_DECAY = ((1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4))


def fog(image: NDArray[np.uint8], severity: int, rng: np.random.Generator) -> NDArray[np.uint8]:
    strength, decay = FOG_STRENGTH_AND_DECAY[severity - 1]
    height, width = image.shape[:2]
    side = 2 ** (max(height, width, 2) - 1).bit_length()
    density = plasma_fractal(side, decay, rng)[:height, :width, np.newaxis].astype(np.float32)
    brightest = float(np.max(image)) / MAX_LEVEL
    foggy = image.astype(np.float32) / MAX_LEVEL + strength * density
    scaled = foggy * (MAX_LEVEL * brightest / (brightest + strength))
    return to_uint8(scaled.astype(np.float32))


def plasma_fractal(side: int, decay: float, rng: np.random.Generator) -> NDArray[np.float64]:
    field = np.zeros((side, side))
    amplitude = 1.0
    step = side

    def displaced(neighbour_sum: NDArray[np.float64]) -> NDArray[np.float64]:
        return neighbour_sum / 4 + rng.uniform(-amplitude, amplitude, neighbour_sum.shape)

    while step >= 2:
        half = step // 2
        corners = field[::step, ::step]
        rows = corners + np.roll(corners, -1, axis=0)
        columns = corners + np.roll(corners, -1, axis=1)
        centres = displaced(rows + np.roll(rows, -1, axis=1))
        field[half::step, half::step] = centres
        horizontal = displaced(columns + centres + np.roll(centres, 1, axis=0))
        vertical = displaced(rows + centres + np.roll(centres, 1, axis=1))
        field[::step, half::step] = horizontal
        field[half::step, ::step] = vertical
        step = half
        amplitude /= decay**2
    lowest, highest = np.min(field), np.max(field)
    return (field - lowest) / (highest - lowest)
