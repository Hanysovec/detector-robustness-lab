from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def load_rgb(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)
