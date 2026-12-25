"""IoU-aware anchor heads (vedadet TinaFace) -> face boxes in original image pixels.

Matches vedadet ``IoUBBoxAnchorConverter`` + ``lb_nms`` test-time decoding: octave
anchors, ``DeltaXYWHBBoxCoder`` deltas clipped to the input, ``sigmoid(cls) **
(2 * alpha) * sigmoid(iou) ** (2 * (1 - alpha))`` scores, box scale and original
height filters, greedy NMS without the +1 area offset. Heads (``concat(cls, iou)``,
deltas per stride) are found by CHW or HWC shape: compiled output order differs.
"""

from functools import lru_cache

import numpy as np

DECODER = "iou_aware_anchor"
WH_RATIO_CLIP = 16 / 1000
NMS_COMPACTION = 64


@lru_cache(maxsize=16)
def level_anchors(
    stride: int,
    rows: int,
    cols: int,
    octave_base_scale: float,
    scales_per_octave: int,
    ratios: tuple[float, ...],
) -> np.ndarray:
    scales = np.float32(
        np.array([2 ** (i / scales_per_octave) for i in range(scales_per_octave)])
        * octave_base_scale
    )
    h_ratios = np.sqrt(np.asarray(ratios, dtype=np.float32))
    w_ratios = np.float32(1) / h_ratios
    widths = (stride * w_ratios[:, None] * scales[None, :]).reshape(-1)
    heights = (stride * h_ratios[:, None] * scales[None, :]).reshape(-1)
    base = np.stack(
        (-0.5 * widths, -0.5 * heights, 0.5 * widths, 0.5 * heights), axis=-1
    ).astype(np.float32)
    shift_y, shift_x = np.meshgrid(
        np.arange(rows) * stride, np.arange(cols) * stride, indexing="ij"
    )
    shifts = np.stack(
        (shift_x.ravel(), shift_y.ravel(), shift_x.ravel(), shift_y.ravel()), axis=-1
    ).astype(np.float32)
    result = (base[None, :, :] + shifts[:, None, :]).reshape(-1, 4)
    result.setflags(write=False)
    return result


def _level_heads(
    outputs: list[np.ndarray], sides: list[tuple[int, int]], anchors_per_cell: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    widths = {"cls_iou": 2 * anchors_per_cell, "deltas": 4 * anchors_per_cell}
    expected = {}
    for level, (rows, cols) in enumerate(sides):
        for kind, width in widths.items():
            expected[(width, rows, cols)] = (level, kind, False)
            expected[(rows, cols, width)] = (level, kind, True)
    if len(expected) != 4 * len(sides):
        raise ValueError("IoU-aware anchor head shapes are ambiguous")
    found = {}
    for output in outputs:
        value = np.asarray(output, dtype=np.float32)
        while value.ndim > 3 and value.shape[0] == 1:
            value = value[0]
        key = expected.get(value.shape)
        if key is None:
            raise ValueError(f"Unsupported IoU-aware anchor head shape {value.shape}")
        level, kind, channels_last = key
        if (level, kind) in found:
            raise ValueError("Duplicate IoU-aware anchor head")
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite IoU-aware anchor head")
        hwc = value if channels_last else value.transpose(1, 2, 0)
        found[(level, kind)] = hwc.reshape(-1, widths[kind])
    if len(found) != 2 * len(sides):
        raise ValueError("IoU-aware anchor decode needs cls/IoU and deltas per stride")
    return [
        (found[(level, "cls_iou")], found[(level, "deltas")])
        for level in range(len(sides))
    ]


def _greedy_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """vedadet ``nms_cpu``: greedy in descending score order, float32 IoU > t drops.

    Each kept box tests the contiguous score-ordered tail; suppressed boxes are
    compacted out every ``NMS_COMPACTION`` kept boxes, which does not change the result.
    """
    alive = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = (np.ascontiguousarray(column) for column in boxes[alive].T)
    areas = (x2 - x1) * (y2 - y1)
    limit = np.float32(threshold)
    keep = []
    while len(alive):
        suppressed = np.zeros(len(alive), dtype=bool)
        position = kept = 0
        while position < len(alive) and kept < NMS_COMPACTION:
            if not suppressed[position]:
                keep.append(alive[position])
                kept += 1
                tail = slice(position + 1, None)
                width = np.maximum(
                    np.float32(0),
                    np.minimum(x2[position], x2[tail])
                    - np.maximum(x1[position], x1[tail]),
                )
                height = np.maximum(
                    np.float32(0),
                    np.minimum(y2[position], y2[tail])
                    - np.maximum(y1[position], y1[tail]),
                )
                intersection = width * height
                iou = intersection / (areas[position] + areas[tail] - intersection)
                suppressed[tail] |= iou > limit
            position += 1
        rest = position + np.nonzero(~suppressed[position:])[0]
        alive, x1, y1, x2, y2, areas = (
            values[rest] for values in (alive, x1, y1, x2, y2, areas)
        )
    return np.asarray(keep, dtype=np.int64)


def decode(
    outputs: list[np.ndarray],
    params: dict,
    geometry: dict,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if params.get("decoder") != DECODER:
        raise ValueError(f"decode_cfg.decoder must be {DECODER!r}")
    height, width = (int(value) for value in params["size"])
    strides = [int(stride) for stride in params["anchor_strides"]]
    ratios = tuple(float(ratio) for ratio in params["anchor_ratios"])
    scales_per_octave = int(params["anchor_scales_per_octave"])
    anchors_per_cell = len(ratios) * scales_per_octave
    sides = [(-(-height // stride), -(-width // stride)) for stride in strides]
    means = np.asarray(params["delta_means"], dtype=np.float32)
    stds = np.asarray(params["delta_stds"], dtype=np.float32)
    alpha = float(params["score_alpha"])
    max_ratio = np.float32(abs(np.log(WH_RATIO_CLIP)))
    all_boxes, all_scores = [], []
    for stride, (rows, cols), (cls_iou, deltas) in zip(
        strides, sides, _level_heads(outputs, sides, anchors_per_cell), strict=True
    ):
        anchors = level_anchors(
            stride,
            rows,
            cols,
            float(params["anchor_octave_base_scale"]),
            scales_per_octave,
            ratios,
        )
        logits = cls_iou.reshape(rows * cols, 2, anchors_per_cell)
        with np.errstate(over="ignore"):
            cls_prob = 1 / (1 + np.exp(-logits[:, 0].reshape(-1)))
            iou_prob = 1 / (1 + np.exp(-logits[:, 1].reshape(-1)))
        all_scores.append(
            np.power(cls_prob, np.float32(2 * alpha))
            * np.power(iou_prob, np.float32(2 * (1 - alpha)))
        )
        delta = deltas.reshape(-1, 4) * stds + means
        sizes = anchors[:, 2:] - anchors[:, :2]
        centers = (anchors[:, :2] + anchors[:, 2:]) * np.float32(0.5)
        decoded_sizes = sizes * np.exp(np.clip(delta[:, 2:], -max_ratio, max_ratio))
        decoded_centers = centers + sizes * delta[:, :2]
        boxes = np.concatenate(
            (
                decoded_centers - decoded_sizes * np.float32(0.5),
                decoded_centers + decoded_sizes * np.float32(0.5),
            ),
            axis=1,
        )
        all_boxes.append(
            np.clip(boxes, 0, np.asarray([width, height] * 2, dtype=np.float32))
        )
    boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
    box_scale = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    min_scale, max_scale = (float(value) for value in params["box_scale_range"])
    kept = (box_scale >= max(1.0, min_scale)) & (box_scale <= max_scale)
    boxes, scores = boxes[kept], scores[kept]
    original_height, original_width = geometry["original_size"]
    scale_x = np.float32(width / original_width)
    scale_y = np.float32(height / original_height)
    boxes = boxes / np.asarray([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
    kept = (boxes[:, 3] - boxes[:, 1]) >= float(params["min_original_box_height"])
    threshold = float(params["conf_thres"] if conf_thres is None else conf_thres)
    kept &= scores > threshold
    boxes, scores = boxes[kept], scores[kept]
    nms_threshold = float(params["iou_thres"] if iou_thres is None else iou_thres)
    if not 0 < nms_threshold < 1:
        raise ValueError("IoU-aware anchor NMS threshold must lie in (0, 1)")
    keep = _greedy_nms(boxes, scores, nms_threshold)
    return boxes[keep], scores[keep]


def add_arguments(argument_parser, customer_contract):
    params = customer_contract["inference"]["params"]
    argument_parser.add_argument(
        "--conf-thres", type=float, default=params["conf_thres"]
    )
    argument_parser.add_argument("--iou-thres", type=float, default=params["iou_thres"])


def summarize(outputs, customer_contract, geometry, args, output_dir, source):
    boxes, scores = decode(
        outputs,
        customer_contract["inference"]["params"],
        geometry,
        args.conf_thres,
        args.iou_thres,
    )
    return {
        "task": "face_detection",
        "detection_count": len(scores),
        "detections": [
            {
                "class_index": 0,
                "bbox_xyxy": [float(v) for v in box],
                "score": float(score),
            }
            for box, score in zip(boxes, scores, strict=True)
        ],
    }


def prediction_records(outputs, customer_contract, geometry, args, image_id):
    boxes, scores = decode(
        outputs,
        customer_contract["inference"]["params"],
        geometry,
        args.conf_thres,
        args.iou_thres,
    )
    return [
        {
            "image_id": image_id,
            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
            "score": float(s),
        }
        for b, s in zip(boxes, scores, strict=True)
    ]
