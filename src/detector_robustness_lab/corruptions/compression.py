from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

JPEG_QUALITY = (25, 18, 15, 10, 7)


def jpeg_compression(
    image: NDArray[np.uint8], severity: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    buffer = BytesIO()
    Image.fromarray(image).save(
        buffer, format="JPEG", quality=JPEG_QUALITY[severity - 1], subsampling="4:2:0"
    )
    with Image.open(buffer) as compressed:
        return np.array(compressed, dtype=np.uint8)
