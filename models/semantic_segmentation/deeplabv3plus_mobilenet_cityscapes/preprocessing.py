"""Image preprocessing: letterbox resize to the model input and channel normalization.

Read the image with OpenCV, convert BGR to RGB, resize keeping the aspect ratio, pad to the
model input size with the declared value, scale to [0, 1], and normalize with the declared
mean and std. Returns a float32 HWC tensor and the letterbox geometry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError, import_optional


def preprocess(
    source: Path, customer_contract: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    cv2 = import_optional("cv2", "install the packages in requirements.txt")
    params = customer_contract["preprocessing"]["params"]
    original = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if original is None:
        raise PackageError(f"cannot read the input image {source}")
    image = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    height, width = (int(value) for value in params["size"])
    source_height, source_width = image.shape[:2]
    ratio = min(height / source_height, width / source_width)
    resized = cv2.resize(
        image,
        (round(source_width * ratio), round(source_height * ratio)),
        interpolation=cv2.INTER_LINEAR,
    )
    pad_width, pad_height = width - resized.shape[1], height - resized.shape[0]
    left, top = pad_width // 2, pad_height // 2
    pad_value = int(params["pad_value"])
    padded = cv2.copyMakeBorder(
        resized,
        top,
        pad_height - top,
        left,
        pad_width - left,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    tensor = (
        padded.astype(np.float32) / np.float32(255)
        - np.asarray(params["mean"], dtype=np.float32)
    ) / np.asarray(params["std"], dtype=np.float32)
    geometry = {
        "original_size": [source_height, source_width],
        "ratio": ratio,
        "pad": [float(left), float(top)],
        "input_size": [height, width],
    }
    return np.ascontiguousarray(tensor), geometry
