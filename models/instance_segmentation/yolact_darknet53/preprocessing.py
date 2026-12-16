"""Upstream FastBaseTransform: float BGR bilinear resize, normalize, then RGB."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional
from package_common import PackageError


def preprocess(source: Path, customer_contract: dict) -> tuple[np.ndarray, dict]:
    params = customer_contract["preprocessing"]["params"]
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise PackageError(f"Cannot read YOLACT image {source}")
    size = params["size"]
    tensor = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    tensor = torch.nn.functional.interpolate(
        tensor, (size, size), mode="bilinear", align_corners=False
    )
    if params["backbone"] == "resnet":
        tensor = (
            tensor - torch.tensor(params["mean_bgr"])[None, :, None, None]
        ) / torch.tensor(params["std_bgr"])[None, :, None, None]
    else:
        tensor = tensor / 255
    tensor = tensor[0, [2, 1, 0]].permute(1, 2, 0).contiguous().numpy()
    return tensor, {"original_size": list(image.shape[:2]), "input_size": [size, size]}
