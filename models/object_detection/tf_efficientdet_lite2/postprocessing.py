"""EfficientDet raw-head box decoding using upstream anchor and class conventions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from package_common import PackageError


@dataclass(frozen=True)
class EfficientDetProfile:
    size: int
    anchor_scale: float
    aspect_ratios: list
    min_level: int
    max_level: int
    num_scales: int
    n_classes: int
    topk: int
    max_det: int
    iou_thres: float

    @property
    def levels(self):
        return tuple(range(self.min_level, self.max_level + 1))

    @property
    def anchors_per_location(self):
        return self.num_scales * len(self.aspect_ratios)

    def feature_size(self, level):
        return (self.size + (1 << level) - 1) // (1 << level)


@dataclass(frozen=True)
class PreparedImage:
    ratio: float
    height: int
    width: int


@dataclass(frozen=True)
class Detections:
    boxes: np.ndarray
    scores: np.ndarray
    category_ids: np.ndarray


def _ratio_pair(ratio: tuple[float, float] | float) -> tuple[float, float]:
    """Upstream Anchors: pairs are (x, y); a scalar r is (sqrt(r), 1 / sqrt(r))."""
    if isinstance(ratio, (tuple, list)):
        return ratio
    ratio_x = float(np.sqrt(ratio))
    return ratio_x, 1.0 / ratio_x


def anchors_for_level(height: int, width: int, spec: EfficientDetProfile) -> np.ndarray:
    """Reproduce effdet.anchors.Anchors._generate_boxes ordering and geometry."""
    stride_y, stride_x = spec.size / height, spec.size / width
    centers_x, centers_y = np.meshgrid(
        np.arange(width, dtype=np.float32) * stride_x + stride_x / 2,
        np.arange(height, dtype=np.float32) * stride_y + stride_y / 2,
    )
    centers_x, centers_y = centers_x.reshape(-1), centers_y.reshape(-1)
    variants: list[np.ndarray] = []
    for octave in range(spec.num_scales):
        for ratio_x, ratio_y in map(_ratio_pair, spec.aspect_ratios):
            half_width = (
                spec.anchor_scale
                / 2
                * stride_x
                * 2 ** (octave / spec.num_scales)
                * ratio_x
            )
            half_height = (
                spec.anchor_scale
                / 2
                * stride_y
                * 2 ** (octave / spec.num_scales)
                * ratio_y
            )
            variants.append(
                np.stack(
                    (
                        centers_y - half_height,
                        centers_x - half_width,
                        centers_y + half_height,
                        centers_x + half_width,
                    ),
                    axis=-1,
                )
            )
    return np.stack(variants, axis=1).reshape(-1, 4)


def suppress_overlaps(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    max_count: int,
    iou_thres: float,
) -> np.ndarray:
    """Class-wise greedy NMS with upstream's 0.5 IoU threshold."""
    selected: list[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        while indices.size:
            candidate = int(indices[0])
            selected.append(candidate)
            remainder = indices[1:]
            if not remainder.size:
                break
            overlap_min = np.maximum(boxes[candidate, :2], boxes[remainder, :2])
            overlap_max = np.minimum(boxes[candidate, 2:], boxes[remainder, 2:])
            intersection = np.prod(np.maximum(overlap_max - overlap_min, 0), axis=1)
            candidate_area = np.prod(
                np.maximum(boxes[candidate, 2:] - boxes[candidate, :2], 0)
            )
            remaining_area = np.prod(
                np.maximum(boxes[remainder, 2:] - boxes[remainder, :2], 0), axis=1
            )
            indices = remainder[
                intersection
                / np.maximum(candidate_area + remaining_area - intersection, 1e-9)
                <= iou_thres
            ]
    return np.asarray(
        sorted(selected, key=lambda index: -scores[index])[:max_count], dtype=np.int64
    )


def decode_heads(
    outputs: list[np.ndarray],
    prepared: PreparedImage,
    spec: EfficientDetProfile,
    category_ids: list[int],
) -> Detections:
    """Decode class and box levels to benchmark-neutral xyxy / score / zero-based label."""
    levels = spec.levels
    if len(outputs) != 2 * len(levels):
        raise ValueError(
            f"EfficientDet expects {2 * len(levels)} raw heads, got {len(outputs)}"
        )
    anchors_per_location = spec.anchors_per_location
    class_rows: list[np.ndarray] = []
    box_rows: list[np.ndarray] = []
    anchor_rows: list[np.ndarray] = []
    for index, level in enumerate(levels):
        class_head, box_head = (
            np.asarray(outputs[index]),
            np.asarray(outputs[index + len(levels)]),
        )
        height, width = spec.feature_size(level), spec.feature_size(level)
        if class_head.shape != (
            1,
            anchors_per_location * spec.n_classes,
            height,
            width,
        ) or box_head.shape != (1, anchors_per_location * 4, height, width):
            raise ValueError(
                f"Unexpected level {level} heads: {class_head.shape}, {box_head.shape}"
            )
        class_rows.append(class_head.transpose(0, 2, 3, 1).reshape(-1, spec.n_classes))
        box_rows.append(box_head.transpose(0, 2, 3, 1).reshape(-1, 4))
        anchor_rows.append(anchors_for_level(height, width, spec))
    logits = np.concatenate(class_rows)
    offsets = np.concatenate(box_rows)
    anchors = np.concatenate(anchor_rows)
    if len(logits) != len(anchors):
        raise ValueError("EfficientDet head and anchor counts differ")
    limit = min(spec.topk, logits.size)
    top = np.argpartition(logits.ravel(), -limit)[-limit:]
    top = top[np.argsort(-logits.ravel()[top], kind="stable")]
    anchor_indices, labels = np.divmod(top, spec.n_classes)
    # Keep upstream top-k selection, but unused training-head columns must not
    # consume the benchmark's global detection budget during class-wise NMS.
    valid_categories = np.isin(labels + 1, category_ids)
    top = top[valid_categories]
    anchor_indices = anchor_indices[valid_categories]
    labels = labels[valid_categories]
    selected_offsets, selected_anchors = (
        offsets[anchor_indices],
        anchors[anchor_indices],
    )
    center_y = (selected_anchors[:, 0] + selected_anchors[:, 2]) / 2
    center_x = (selected_anchors[:, 1] + selected_anchors[:, 3]) / 2
    anchor_h = selected_anchors[:, 2] - selected_anchors[:, 0]
    anchor_w = selected_anchors[:, 3] - selected_anchors[:, 1]
    box_h = np.exp(selected_offsets[:, 2]) * anchor_h
    box_w = np.exp(selected_offsets[:, 3]) * anchor_w
    predicted_y = selected_offsets[:, 0] * anchor_h + center_y
    predicted_x = selected_offsets[:, 1] * anchor_w + center_x
    boxes = np.stack(
        (
            predicted_x - box_w / 2,
            predicted_y - box_h / 2,
            predicted_x + box_w / 2,
            predicted_y + box_h / 2,
        ),
        axis=1,
    )
    ratio = prepared.ratio
    pad_x = pad_y = 0
    image_height, image_width = prepared.height, prepared.width
    # Upstream clips to original image extent in resized coordinates before NMS.
    boxes = np.clip(
        boxes,
        0,
        (
            image_width * ratio + pad_x,
            image_height * ratio + pad_y,
            image_width * ratio + pad_x,
            image_height * ratio + pad_y,
        ),
    )
    scores = 1 / (1 + np.exp(-np.clip(logits.ravel()[top], -88, 88)))
    selection = suppress_overlaps(boxes, scores, labels, spec.max_det, spec.iou_thres)
    boxes = boxes[selection]
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - pad_x) / ratio
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - pad_y) / ratio
    # Upstream COCO parser uses category IDs directly for this 90-class checkpoint.
    # Class column in the upstream prediction bench is class index + 1.
    # Datasets owns COCO category IDs; map valid 1..90 IDs to its contiguous zero-based labels.
    return Detections(
        boxes=boxes, scores=scores[selection], category_ids=labels[selection] + 1
    )


def ordered_heads(
    outputs: list[np.ndarray], spec: EfficientDetProfile
) -> list[np.ndarray]:
    """Match class and box heads by exact shape, not compiler output order."""
    if len(outputs) != 2 * len(spec.levels):
        raise PackageError("EfficientDet raw head count differs")
    heads = []
    consumed = set()
    for channels in (
        spec.anchors_per_location * spec.n_classes,
        spec.anchors_per_location * 4,
    ):
        for level in spec.levels:
            size = spec.feature_size(level)
            matches = []
            for index, output in enumerate(outputs):
                value = np.asarray(output)
                if value.shape == (1, channels, size, size):
                    matches.append((index, value))
                elif value.shape == (size, size, channels):
                    matches.append((index, value.transpose(2, 0, 1)[None]))
                elif value.shape == (1, size, size, channels):
                    matches.append((index, value.transpose(0, 3, 1, 2)))
            if len(matches) != 1 or matches[0][0] in consumed:
                raise PackageError(
                    f"Missing, duplicate or ambiguous EfficientDet head at level {level}"
                )
            index, value = matches[0]
            if value.dtype != np.float32 or not np.isfinite(value).all():
                raise PackageError("EfficientDet heads must be finite float32")
            heads.append(value)
            consumed.add(index)
    return heads


def add_arguments(argument_parser: Any, customer_contract: dict[str, Any]) -> None:
    params = customer_contract["inference"]["params"]
    argument_parser.add_argument(
        "--conf-thres", type=float, default=params["conf_thres"]
    )
    argument_parser.add_argument("--iou-thres", type=float, default=params["iou_thres"])


def decode(outputs, params, conf_thres, iou_thres, geometry):
    if not 0 <= conf_thres <= 1 or not 0 <= iou_thres <= 1:
        raise PackageError("Detection thresholds must be within [0, 1]")
    height, width = geometry["input_size"]
    if height != width or geometry["pad"] != [0, 0] or geometry["ratio"] <= 0:
        raise PackageError("EfficientDet requires square top-left geometry")
    spec = EfficientDetProfile(
        size=height,
        iou_thres=iou_thres,
        **{
            key: params[key]
            for key in (
                "anchor_scale",
                "aspect_ratios",
                "min_level",
                "max_level",
                "num_scales",
                "n_classes",
                "topk",
                "max_det",
            )
        },
    )
    original_height, original_width = geometry["original_size"]
    prepared = PreparedImage(geometry["ratio"], original_height, original_width)
    ids = params["category_ids"]
    if len(ids) != len(set(ids)) or not all(
        type(x) is int and 1 <= x <= spec.n_classes for x in ids
    ):
        raise PackageError("Invalid training-head category order")
    result = decode_heads(ordered_heads(outputs, spec), prepared, spec, ids)
    category_index = {category_id: index for index, category_id in enumerate(ids)}
    keep = [
        index
        for index, (score, category_id) in enumerate(
            zip(result.scores, result.category_ids, strict=True)
        )
        if score >= conf_thres and int(category_id) in category_index
    ]
    labels = np.asarray(
        [category_index[int(result.category_ids[index])] for index in keep],
        dtype=np.int64,
    )
    return result.boxes[keep], result.scores[keep], labels


def summarize(
    outputs, customer_contract, geometry, args, output_dir: Path, source: Path
):
    boxes, scores, labels = decode(
        outputs,
        customer_contract["inference"]["params"],
        args.conf_thres,
        args.iou_thres,
        geometry,
    )
    records = [
        {"class_index": int(label), "score": float(score), "bbox_xyxy": box.tolist()}
        for box, score, label in zip(boxes, scores, labels, strict=True)
    ]
    return {
        "task": customer_contract["task"],
        "detections": records,
        "detection_count": len(records),
    }


def prediction_records(outputs, customer_contract, geometry, args, image_id):
    boxes, scores, labels = decode(
        outputs,
        customer_contract["inference"]["params"],
        args.conf_thres,
        args.iou_thres,
        geometry,
    )
    return [
        {
            "image_id": image_id,
            "label": int(label),
            "score": float(score),
            "bbox": [
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1]),
            ],
        }
        for box, score, label in zip(boxes, scores, labels, strict=True)
    ]
