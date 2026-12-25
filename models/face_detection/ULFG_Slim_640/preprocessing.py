"""Upstream PredictionTransform: OpenCV linear RGB stretch, external (x-127)/128."""

from pathlib import Path

import cv2
import numpy as np


def preprocess(source: Path, customer_contract: dict) -> tuple[np.ndarray, dict]:
    config = {
        key: customer_contract["preprocessing"]["params"][key]
        for key in ("size", "interpolation", "mean", "std")
    }
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {source}")
    height, width = config["size"]
    if config != {
        "size": [height, width],
        "interpolation": "opencv-linear",
        "mean": [127.0] * 3,
        "std": [128.0] * 3,
    }:
        raise ValueError(
            "ULFG requires external RGB mean 127 / std 128 and OpenCV linear resize"
        )
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = (cv2.resize(rgb, (width, height)).astype(np.float32) - 127.0) / 128.0
    return np.ascontiguousarray(tensor), {
        "original_size": list(image.shape[:2]),
        "input_size": [height, width],
    }
