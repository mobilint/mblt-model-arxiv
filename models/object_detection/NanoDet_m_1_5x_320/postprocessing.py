"""Decode NanoDet raw GFL heads into detections in original image pixels.

Each head holds 80 class logits then four ``reg_max + 1``-bin box distributions per grid
cell. Classes are sigmoided and kept above ``conf_thres``; each distribution is a stable
softmax projected onto its bins and scaled by the stride from the cell center
(``center_offset`` cells in). Boxes are clipped to the network input, suppressed with
class-aware NMS, then mapped back through the warp. This module never selects benchmark
samples or computes a score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError


def add_arguments(argument_parser: Any, customer_contract: dict[str, Any]) -> None:
    params = customer_contract["inference"]["params"]
    argument_parser.add_argument(
        "--conf-thres",
        type=float,
        default=params["conf_thres"],
        help="class score threshold (default: %(default)s, the validated value)",
    )
    argument_parser.add_argument(
        "--iou-thres",
        type=float,
        default=params["iou_thres"],
        help="class-aware NMS IoU threshold (default: %(default)s, the validated value)",
    )


def _nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    labels: np.ndarray | None = None,
    max_det: int = 300,
) -> np.ndarray:
    """Greedy IoU suppression. ``labels`` offsets each box into a disjoint
    coordinate region per class (Ultralytics-style class-aware NMS) so
    candidates from different classes never suppress one another.

    Candidates are materialised once in descending-score order and the
    surviving set is compacted after each suppression pass, so every pass
    reads contiguous memory and the box areas are computed once instead of
    over the whole candidate array on every iteration -- the same hoist
    mblt-vision's ``non_max_suppression`` applies. The kept indices are
    identical to re-indexing the original arrays per iteration.
    """
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    if labels is not None:
        boxes = boxes + labels.astype(boxes.dtype)[:, None] * 7680.0
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = np.ascontiguousarray(boxes[order, :4].T)
    area = (x2 - x1) * (y2 - y1)
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        keep.append(int(order[0]))
        head_x1, head_y1, head_x2, head_y2, head_area = (
            x1[0],
            y1[0],
            x2[0],
            y2[0],
            area[0],
        )
        order, x1, y1, x2, y2, area = (
            order[1:],
            x1[1:],
            y1[1:],
            x2[1:],
            y2[1:],
            area[1:],
        )
        if not order.size:
            break
        overlap = np.maximum(0, np.minimum(head_x2, x2) - np.maximum(head_x1, x1)) * (
            np.maximum(0, np.minimum(head_y2, y2) - np.maximum(head_y1, y1))
        )
        # torchvision.ops.nms, which Ultralytics calls, divides without an epsilon and
        # suppresses only an IoU above the threshold. Two zero-area boxes give 0 / 0 = NaN,
        # which compares False and so keeps the candidate.
        with np.errstate(divide="ignore", invalid="ignore"):
            overlap_ratio = overlap / (head_area + area - overlap)
        selected = ~(overlap_ratio > threshold)
        order, x1, y1, x2, y2, area = (
            order[selected],
            x1[selected],
            y1[selected],
            x2[selected],
            y2[selected],
            area[selected],
        )
    return np.asarray(keep, dtype=np.int64)


def _heads_by_side(
    outputs: list[np.ndarray], raw_channels: int
) -> dict[int, np.ndarray]:
    heads: dict[int, np.ndarray] = {}
    for output in outputs:
        raw = np.asarray(output, dtype=np.float32)
        if raw.ndim == 4 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 3:
            raise PackageError(f"Invalid NanoDet head shape: {raw.shape}")
        if raw.shape[0] == raw_channels:
            raw = raw.transpose(1, 2, 0)
        if raw.shape[-1] != raw_channels or raw.shape[0] != raw.shape[1]:
            raise PackageError(f"Invalid NanoDet head layout: {raw.shape}")
        side = raw.shape[0]
        if side in heads or not np.isfinite(raw).all():
            raise PackageError("Duplicate or nonfinite NanoDet head")
        heads[side] = raw
    return heads


def detections(
    outputs: list[np.ndarray],
    customer_contract: dict[str, Any],
    geometry: dict[str, Any],
    conf_thres: float,
    iou_thres: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xyxy boxes in original pixels, scores, class indices)``."""
    params = customer_contract["inference"]["params"]
    classes, reg_max = int(params["n_classes"]), int(params["reg_max"])
    size = int(geometry["input_size"][0])
    raw_channels = classes + 4 * (reg_max + 1)
    heads = _heads_by_side(outputs, raw_channels)
    if len(heads) != len(params["strides"]):
        raise PackageError("NanoDet output count differs from the declared strides")
    all_boxes, all_scores, all_labels = [], [], []
    for stride in params["strides"]:
        side = (size + stride - 1) // stride
        if side not in heads:
            raise PackageError(f"Missing NanoDet stride {stride} head")
        raw = heads[side].reshape(-1, raw_channels)
        scores = 1 / (1 + np.exp(-np.clip(raw[:, :classes], -88, 88)))
        rows, labels = np.nonzero(scores > conf_thres)
        if not len(rows):
            continue
        distribution = raw[:, classes:].reshape(-1, 4, reg_max + 1)
        distribution = np.exp(distribution - distribution.max(axis=2, keepdims=True))
        distribution /= distribution.sum(axis=2, keepdims=True)
        distances = (distribution @ np.arange(reg_max + 1, dtype=np.float32)) * stride
        y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        center = (
            np.stack([x.ravel(), y.ravel()], axis=1).astype(np.float32)
            + params["center_offset"]
        ) * stride
        boxes = np.concatenate(
            [center - distances[:, :2], center + distances[:, 2:]], axis=1
        )
        # Upstream clips in network coordinates before class-aware NMS.
        boxes = np.clip(boxes, 0, size)
        all_boxes.append(boxes[rows])
        all_scores.append(scores[rows, labels])
        all_labels.append(labels)
    if not all_boxes:
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    keep = _nms(boxes, scores, iou_thres, labels, max_det=int(params["max_det"]))
    boxes = boxes[keep].copy()
    (height, width), (scale_x, scale_y), (pad_x, pad_y) = (
        geometry["original_size"],
        geometry["scale"],
        geometry["pad"],
    )
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale_x, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale_y, 0, height)
    return boxes, scores[keep], labels[keep]


def prediction_records(
    outputs: list[np.ndarray],
    customer_contract: dict[str, Any],
    geometry: dict[str, Any],
    args: Any,
    image_id: int,
) -> list[dict[str, Any]]:
    """Benchmark records: one `[x, y, width, height]` box in original pixels per detection."""
    boxes, scores, labels = detections(
        outputs, customer_contract, geometry, args.conf_thres, args.iou_thres
    )
    return [
        {
            "image_id": image_id,
            "bbox": [
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1]),
            ],
            "score": float(score),
            "label": int(label),
        }
        for box, score, label in zip(boxes, scores, labels, strict=True)
    ]


def summarize(
    outputs, customer_contract, geometry, args, output_dir: Path, source: Path
):
    boxes, scores, labels = detections(
        outputs, customer_contract, geometry, args.conf_thres, args.iou_thres
    )
    return {
        "task": customer_contract["task"],
        "detections": [
            {
                "class_index": int(label),
                "score": float(score),
                "bbox_xyxy": [float(value) for value in box],
            }
            for box, score, label in zip(boxes, scores, labels, strict=True)
        ],
    }
