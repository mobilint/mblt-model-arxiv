"""EfficientDet RGB float input: PIL bilinear, floor resize and top-left padding."""

from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError
from PIL import Image


def preprocess(source: Path, customer_contract: dict[str, Any]):
    params = customer_contract["preprocessing"]["params"]
    if (params["interpolation"], params["placement"], params["resize_rounding"]) != (
        "bilinear",
        "top-left",
        "floor",
    ):
        raise PackageError("Unsupported EfficientDet resize convention")
    target_height, target_width = params["size"]
    mean, std = (
        np.asarray(params["mean"], dtype=np.float32),
        np.asarray(params["std"], dtype=np.float32),
    )
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):
        raise PackageError(
            "EfficientDet normalization needs three finite means and positive standard deviations"
        )
    with Image.open(source) as handle:
        image = handle.convert("RGB")
    width, height = image.size
    ratio = min(target_height / height, target_width / width)
    resized = image.resize(
        (int(width * ratio), int(height * ratio)), Image.Resampling.BILINEAR
    )
    fill = (
        tuple(round(255 * x) for x in params["mean"])
        if params["fill_color"] == "mean"
        else (int(params["fill_color"]),) * 3
    )
    canvas = Image.new("RGB", (target_width, target_height), fill)
    canvas.paste(resized, (0, 0))
    tensor = np.asarray(canvas, dtype=np.float32)
    tensor -= mean * 255
    tensor /= std * 255
    return np.ascontiguousarray(tensor), {
        "original_size": [height, width],
        "ratio": ratio,
        "pad": [0, 0],
        "input_size": [target_height, target_width],
    }
