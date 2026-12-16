"""YOLACT raw heads and upstream class-aware Fast NMS (dbolya/yolact, MIT)."""

from collections.abc import Iterator
from functools import lru_cache
from math import ceil, sqrt

import numpy as np
import torch
import torch.nn.functional
from pydantic import BaseModel, ConfigDict


class RawHeads(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    loc: np.ndarray
    conf: np.ndarray
    coefficients: np.ndarray
    prototype: np.ndarray


class Detections(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    coefficients: np.ndarray
    prototype: np.ndarray


@lru_cache(maxsize=2)
def priors(size: int) -> np.ndarray:
    if size not in {550, 700}:
        raise ValueError("Unsupported YOLACT input size")
    levels = []
    width = ceil(size / 8)
    for _ in range(5):
        levels.append(width)
        width = ceil(width / 2)
    scales = [24, 48, 96, 192, 384]
    if size == 700:
        scales = [int(scale / 550 * 700) for scale in scales]
    values = []
    for width, scale in zip(levels, scales, strict=True):
        for y in range(width):
            for x in range(width):
                for aspect in [1, 0.5, 2]:
                    # Released plain Models preserve upstream's square-anchor bug.
                    extent = scale * sqrt(aspect) / size
                    values.append(
                        [(x + 0.5) / width, (y + 0.5) / width, extent, extent]
                    )
    result = np.array(values, dtype=np.float32)
    result.setflags(write=False)
    return result


def raw_outputs(outputs: list[np.ndarray]) -> RawHeads:
    by_channels = {}
    prototype = None
    for output in outputs:
        value = np.squeeze(np.asarray(output))
        if value.ndim == 3 and value.shape[-1] == 32 and prototype is None:
            prototype = value
        elif value.ndim == 2 and value.shape[-1] in {4, 81, 32}:
            if value.shape[-1] in by_channels:
                raise ValueError("Duplicate YOLACT raw head")
            by_channels[value.shape[-1]] = value
        else:
            raise ValueError(f"Unexpected YOLACT output shape {value.shape}")
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("YOLACT raw heads must be finite float32")
    if set(by_channels) != {4, 81, 32} or prototype is None or len(outputs) != 4:
        raise ValueError("YOLACT requires exactly loc/conf/mask/proto outputs")
    return RawHeads(
        loc=by_channels[4],
        conf=by_channels[81],
        coefficients=by_channels[32],
        prototype=prototype,
    )


def fast_nms(detections: Detections) -> Detections:
    """Use upstream Torch sorting, including its tie behavior; no second threshold."""
    boxes = torch.from_numpy(detections.boxes)
    masks = torch.from_numpy(detections.coefficients)
    scores = torch.from_numpy(detections.scores).T
    candidate = scores.max(dim=0).values > 0.05
    boxes, masks, scores = boxes[candidate], masks[candidate], scores[:, candidate]
    if not len(boxes):
        return Detections(
            boxes=boxes.numpy(),
            scores=np.empty(0, np.float32),
            labels=np.empty(0, np.int64),
            coefficients=masks.numpy(),
            prototype=detections.prototype,
        )
    scores, indices = scores.sort(1, descending=True)
    indices, scores = indices[:, :200].contiguous(), scores[:, :200]
    ordered = boxes[indices]
    coefficients = masks[indices]
    lower = torch.maximum(ordered[:, :, None, :2], ordered[:, None, :, :2])
    upper = torch.minimum(ordered[:, :, None, 2:], ordered[:, None, :, 2:])
    intersection = (upper - lower).clamp(min=0).prod(dim=-1)
    area = (ordered[..., 2:] - ordered[..., :2]).prod(dim=-1)
    iou = intersection / (area[:, :, None] + area[:, None, :] - intersection)
    iou.triu_(diagonal=1)
    keep = iou.max(dim=1).values <= 0.5
    labels = torch.arange(80)[:, None].expand_as(keep)[keep]
    ordered, coefficients, scores = ordered[keep], coefficients[keep], scores[keep]
    scores, indices = scores.sort(0, descending=True)
    indices, scores = indices[:100], scores[:100]
    return Detections(
        boxes=ordered[indices].numpy(),
        scores=scores.numpy(),
        labels=labels[indices].numpy(),
        coefficients=coefficients[indices].numpy(),
        prototype=detections.prototype,
    )


def decode_detections(outputs: list[np.ndarray], size: int) -> Detections:
    heads = raw_outputs(outputs)
    anchors = priors(size)
    count = len(anchors)
    if (
        heads.loc.shape != (count, 4)
        or heads.conf.shape != (count, 81)
        or heads.coefficients.shape != (count, 32)
    ):
        raise ValueError("YOLACT raw heads do not match profile priors")
    # Torch matches the source's float32 exp and arithmetic, not NumPy's implementation.
    loc = torch.from_numpy(heads.loc)
    anchors = torch.tensor(anchors)
    center = anchors[:, :2] + loc[:, :2] * 0.1 * anchors[:, 2:]
    extent = anchors[:, 2:] * torch.exp(loc[:, 2:] * 0.2)
    lower = center - extent / 2
    boxes = torch.cat((lower, lower + extent), dim=1)
    return fast_nms(
        Detections(
            boxes=boxes.numpy(),
            scores=heads.conf[:, 1:],
            labels=np.empty(0, np.int64),
            coefficients=heads.coefficients,
            prototype=heads.prototype,
        )
    )


def binary_masks(
    detections: Detections, height: int, width: int
) -> Iterator[np.ndarray]:
    """Sigmoid, padding-one crop at prototype resolution, then bilinear resize."""
    prototype = torch.from_numpy(detections.prototype)
    ph, pw, _ = prototype.shape
    for start in range(0, len(detections.boxes), 8):
        boxes = torch.from_numpy(detections.boxes[start : start + 8])
        coefficients = torch.from_numpy(detections.coefficients[start : start + 8])
        with torch.no_grad():
            masks = torch.sigmoid(prototype @ coefficients.T)
            scaled = boxes * torch.tensor([pw, ph, pw, ph], dtype=boxes.dtype)
            lower = (torch.minimum(scaled[:, :2], scaled[:, 2:]) - 1).clamp(min=0)
            upper = torch.minimum(
                torch.maximum(scaled[:, :2], scaled[:, 2:]) + 1,
                torch.tensor([pw, ph], dtype=boxes.dtype),
            )
            x = torch.arange(pw, dtype=boxes.dtype).view(1, pw, 1)
            y = torch.arange(ph, dtype=boxes.dtype).view(ph, 1, 1)
            crop = (
                (x >= lower[:, 0])
                & (x < upper[:, 0])
                & (y >= lower[:, 1])
                & (y < upper[:, 1])
            )
            masks = (
                torch.nn.functional.interpolate(
                    (masks * crop).permute(2, 0, 1).unsqueeze(0),
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                > 0.5
            )
            yield from masks.numpy().astype(np.uint8)


def _uncompressed_rle(mask: np.ndarray) -> dict:
    flat = np.asarray(mask, dtype=np.uint8).ravel(order="F") != 0
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def add_arguments(argument_parser, customer_contract) -> None:
    """Quantitative upstream settings are fixed by this versioned adapter."""


def prediction_records(outputs, customer_contract, geometry, args, image_id):
    height, width = geometry["original_size"]
    detections = decode_detections(
        outputs, customer_contract["inference"]["params"]["size"]
    )
    masks = binary_masks(detections, height, width)
    scaled = (
        torch.from_numpy(detections.boxes)
        * torch.tensor([width, height, width, height], dtype=torch.float32)
    ).long()
    lower = torch.minimum(scaled[:, :2], scaled[:, 2:]).clamp(min=0).numpy()
    upper = torch.minimum(
        torch.maximum(scaled[:, :2], scaled[:, 2:]), torch.tensor([width, height])
    ).numpy()
    return [
        {
            "image_id": int(image_id),
            "label": int(label),
            "bbox": [int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])],
            "score": float(score),
            "mask": _uncompressed_rle(mask),
        }
        for lo, hi, score, label, mask in zip(
            lower, upper, detections.scores, detections.labels, masks, strict=True
        )
    ]


def summarize(outputs, customer_contract, geometry, args, output_dir, source):
    return {
        "task": customer_contract["task"],
        "detections": prediction_records(outputs, customer_contract, geometry, args, 0),
    }
