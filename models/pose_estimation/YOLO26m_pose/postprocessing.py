"""Explicit DFL/DFL-free pose contract, reusing the byte-frozen v1 decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pose_runtime
from package_common import PackageError


def _regression_mode(params: dict[str, Any]) -> tuple[bool, int | None]:
    """No inferred regression mode or default DFL width in the v2 contract."""
    dflfree = params.get("dflfree")
    if type(dflfree) is not bool:
        raise PackageError("yolo-pose.v2 requires an explicit boolean dflfree")
    if dflfree:
        if "reg_max" in params:
            raise PackageError("DFL-free pose must not supply reg_max")
        return True, None
    reg_max = params.get("reg_max")
    if type(reg_max) is not int or reg_max < 1:
        raise PackageError("DFL pose requires an explicit positive integer reg_max")
    if reg_max == 1:
        raise PackageError("DFL pose requires reg_max greater than one")
    return False, reg_max


def _singleton_pose_rows(output, n_extra, *, dflfree):
    """Normalize by declared row width, rejecting layouts with two plausible axes."""
    value = np.asarray(output, dtype=np.float32)
    row_width = (6 if dflfree else 5) + n_extra
    other_width = (5 if dflfree else 6) + n_extra
    if value.ndim != 3 or value.shape[0] != 1:
        raise PackageError("Unsupported singleton pose output shape")
    first_width, last_width = value.shape[1:]
    if first_width in (row_width, other_width) and last_width in (
        row_width,
        other_width,
    ):
        raise PackageError("Ambiguous singleton pose output axes")
    if last_width == row_width:
        return value
    if first_width == row_width:
        return value.transpose(0, 2, 1)
    if not dflfree and other_width in (first_width, last_width):
        raise PackageError("DFL pose contract received DFL-free output heads")
    raise PackageError("Singleton pose output width does not match declared mode")


def _dflfree_decoded_heads(outputs, n_extra, input_size):
    """Normalize one-to-one outputs to v1's decoded triplet, never its DFL branch."""
    if not outputs:
        raise PackageError("DFL-free pose needs nonempty output heads")
    if len(outputs) == 1:
        # The end-to-end ONNX head has xyxy, score, class=0, then keypoints.
        value = _singleton_pose_rows(outputs[0], n_extra, dflfree=True)
        if np.any(value[..., 5] != 0):
            raise PackageError("DFL-free pose rows require class index zero")
        decoded = np.concatenate((value[..., :5], value[..., 6:]), axis=-1)
    else:
        decoded = pose_runtime._decoded_pose_output(outputs, n_extra)
        if decoded is None:
            if not pose_runtime._has_split_head(outputs, 4):
                raise PackageError(
                    "DFL-free pose needs split heads or singleton end-to-end pose rows"
                )
            decoded = pose_runtime._decode_dflfree_heads(outputs, n_extra, input_size)
    if not np.isfinite(decoded).all():
        raise PackageError("DFL-free pose outputs must be finite")
    # HWC triplets enter the unchanged v1 decoded path before any reg_max access.
    rows = decoded[0]
    return [rows[None, :, :4], rows[None, :, 4:5], rows[None, :, 5:]]


def add_arguments(argument_parser: Any, customer_contract: dict[str, Any]) -> None:
    pass


def prediction_records(outputs, customer_contract, geometry, args, image_id):
    params = customer_contract["inference"]["params"]
    dflfree, reg_max = _regression_mode(params)
    keypoint_channels = params.get("n_extra")
    if (
        type(keypoint_channels) is not int
        or keypoint_channels <= 0
        or keypoint_channels % 3
    ):
        raise PackageError("yolo-pose.v2 n_extra must be a positive multiple of three")
    # v1 probes reg_max*4-wide heads before singleton rows (width 5 + n_extra).
    if reg_max is not None and 4 * reg_max in (
        keypoint_channels,
        5 + keypoint_channels,
    ):
        raise PackageError("DFL pose n_extra collides with the box head width")
    if dflfree:
        outputs = _dflfree_decoded_heads(
            outputs, params["n_extra"], tuple(geometry["input_size"])
        )
    else:
        if len(outputs) == 1:
            outputs = [
                _singleton_pose_rows(outputs[0], params["n_extra"], dflfree=False)
            ]
        elif pose_runtime._has_split_head(outputs, 4):
            raise PackageError("DFL pose contract received DFL-free output heads")
    return pose_runtime._records(
        outputs,
        image_id,
        tuple(geometry["original_size"]),
        tuple(geometry["input_size"]),
        (geometry["ratio"], tuple(geometry["pad"])),
        reg_max=reg_max,
        n_extra=params["n_extra"],
        threshold=params["conf_thres"],
        iou=params["iou_thres"],
    )


def summarize(
    outputs, customer_contract, geometry, args, output_dir: Path, source: Path
):
    return {
        "task": customer_contract["task"],
        "detections": prediction_records(outputs, customer_contract, geometry, args, 0),
    }
