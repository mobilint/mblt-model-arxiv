"""Image preprocessing: PIL short-edge resize, center crop, and channel normalization.

Read the image with PIL as RGB, resize its short edge to the crop size with bilinear
interpolation (the long edge truncated, as torchvision ``Resize`` does), take the centered
square crop, scale to [0, 1], and normalize with the declared mean and std. The crop is
the evaluated frame: predictions are made and scored on it, so no geometry maps back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError, import_optional


def calibration_image(source: Path, customer_contract: dict[str, Any]) -> np.ndarray:
    """The uint8 RGB crop, before normalization; compile.py calibrates on it."""
    pil = import_optional("PIL.Image", "install the packages in requirements.txt").Image
    size = int(customer_contract["preprocessing"]["params"]["size"])
    try:
        with pil.open(source) as opened:
            image = opened.convert("RGB")
    except OSError as error:
        raise PackageError(f"cannot read {source}: {error}") from error
    width, height = image.size
    resized = (
        (size, int(size * height / width))
        if width <= height
        else (int(size * width / height), size)
    )
    if image.size != resized:
        image = image.resize(resized, pil.Resampling.BILINEAR)
    left, top = round((resized[0] - size) / 2), round((resized[1] - size) / 2)
    return np.asarray(image.crop((left, top, left + size, top + size)), dtype=np.uint8)


def preprocess(
    source: Path, customer_contract: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    params = customer_contract["preprocessing"]["params"]
    crop = calibration_image(source, customer_contract)
    tensor = (
        crop.astype(np.float32) / np.float32(255)
        - np.asarray(params["mean"], dtype=np.float32)
    ) / np.asarray(params["std"], dtype=np.float32)
    size = int(params["size"])
    return np.ascontiguousarray(tensor), {"input_size": [size, size]}
