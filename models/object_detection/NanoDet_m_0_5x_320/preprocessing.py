"""Image preprocessing: NanoDet native-square BGR warp and float normalization.

Read the image with OpenCV as BGR, scale it into the square input (one ratio when
``keep_ratio``, separate x/y ratios otherwise) with ``cv2.warpPerspective`` and its
floating half padding, scale to [0, 1], and normalize with the declared BGR pixel mean
and std divided by 255. Returns a float32 HWC tensor and the warp geometry that maps
network boxes back to the original image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError, import_optional

# Upstream normalizations, in BGR pixel units.
NORMALIZATIONS = {
    "imagenet": ([103.53, 116.28, 123.675], [57.375, 57.12, 58.395]),
    "efficientlite": ([127.0, 127.0, 127.0], [128.0, 128.0, 128.0]),
}


def preprocess(
    source: Path, customer_contract: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    cv2 = import_optional("cv2", "install the packages in requirements.txt")
    params = customer_contract["preprocessing"]["params"]
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise PackageError(f"cannot read the input image {source}")
    size = int(params["size"])
    height, width = image.shape[:2]
    scale_x, scale_y = size / width, size / height
    if params["keep_ratio"]:
        scale_x = scale_y = min(scale_x, scale_y)
    pad_x = (size - width * scale_x) / 2
    pad_y = (size - height * scale_y) / 2
    matrix = np.array(
        [[scale_x, 0, pad_x], [0, scale_y, pad_y], [0, 0, 1]], dtype=np.float64
    )
    # warpPerspective keeps source-origin pixel coordinates and floating half padding.
    warped = cv2.warpPerspective(
        image,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mean_values, std_values = NORMALIZATIONS[params["normalization"]]
    mean = np.array(mean_values, dtype=np.float32).reshape(1, 1, 3) / 255
    std = np.array(std_values, dtype=np.float32).reshape(1, 1, 3) / 255
    tensor = (warped.astype(np.float32) / 255 - mean) / std
    geometry = {
        "original_size": [height, width],
        "input_size": [size, size],
        "scale": [scale_x, scale_y],
        "pad": [pad_x, pad_y],
    }
    return np.ascontiguousarray(tensor), geometry
