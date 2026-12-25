"""Raw SSD face logits/regressions (ULFG or RetinaFace priors) -> hard-NMS face boxes.

A RetinaFace landmark head (10 channels per prior) is accepted and not decoded.

``decode_cfg`` may name another SSD prior layout (``prior_steps`` with one
``prior_min_sizes`` group per step); without both keys the ULFG layout applies.
"""

from functools import lru_cache

import numpy as np

ULFG_PRIOR_STEPS = (8, 16, 32, 64)
ULFG_PRIOR_MIN_SIZES = ((10, 16, 24), (32, 48), (64, 96), (128, 192, 256))
LANDMARK_CHANNELS = 10


@lru_cache(maxsize=2)
def priors(
    height: int,
    width: int,
    steps: tuple[int, ...] = ULFG_PRIOR_STEPS,
    min_sizes: tuple[tuple[int, ...], ...] = ULFG_PRIOR_MIN_SIZES,
) -> np.ndarray:
    values = []
    for stride, sizes in zip(steps, min_sizes, strict=True):
        rows, cols = (height + stride - 1) // stride, (width + stride - 1) // stride
        for row in range(rows):
            for col in range(cols):
                for size in sizes:
                    values.append(
                        (
                            (col + 0.5) / cols,
                            (row + 0.5) / rows,
                            size / width,
                            size / height,
                        )
                    )
    result = np.clip(np.asarray(values, dtype=np.float32), 0, 1)
    result.setflags(write=False)
    return result


def prior_layout(
    params: dict,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    if "prior_steps" not in params and "prior_min_sizes" not in params:
        return ULFG_PRIOR_STEPS, ULFG_PRIOR_MIN_SIZES
    if "prior_steps" not in params or "prior_min_sizes" not in params:
        raise ValueError("SSD prior layout needs both prior_steps and prior_min_sizes")
    steps = tuple(int(step) for step in params["prior_steps"])
    min_sizes = tuple(
        tuple(int(size) for size in sizes) for sizes in params["prior_min_sizes"]
    )
    if len(steps) != len(min_sizes) or not all(min_sizes):
        raise ValueError("SSD prior layout needs one min_sizes group per step")
    # (col + 0.5) / cols equals upstream (col + 0.5) * step / width only here.
    if any(int(dimension) % step for step in steps for dimension in params["size"]):
        raise ValueError(
            "SSD prior layout needs input dimensions divisible by each step"
        )
    return steps, min_sizes


def decode(
    outputs: list[np.ndarray],
    params: dict,
    geometry: dict,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = params["size"]
    anchors = priors(height, width, *prior_layout(params))
    by_channels = {}
    for output in outputs:
        value = np.asarray(output, dtype=np.float32)
        # ArtifactRunner separates batch first. Accept singleton batch and NPU singleton axes.
        value = np.squeeze(value)
        if (
            value.ndim == 2
            and value.shape[0] in (2, 4, LANDMARK_CHANNELS)
            and value.shape[1] == len(anchors)
        ):
            value = value.T
        if value.shape == (len(anchors), LANDMARK_CHANNELS):
            continue
        if (
            value.ndim != 2
            or value.shape[0] != len(anchors)
            or value.shape[1] not in (2, 4)
        ):
            raise ValueError(f"Unsupported ULFG raw output shape {output.shape}")
        if value.shape[1] in by_channels:
            raise ValueError("Duplicate ULFG head")
        by_channels[value.shape[1]] = value
    if set(by_channels) != {2, 4}:
        raise ValueError("ULFG requires logits and SSD location regressions")
    logits, locations = by_channels[2], by_channels[4]
    if not np.isfinite(logits).all() or not np.isfinite(locations).all():
        raise ValueError("Nonfinite ULFG output")
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores = probabilities[:, 1] / probabilities.sum(axis=1)
    selected = scores > float(
        params["conf_thres"] if conf_thres is None else conf_thres
    )
    scores, locations, anchors = (
        scores[selected],
        locations[selected],
        anchors[selected],
    )
    centers = (
        locations[:, :2] * float(params.get("center_variance", 0.1)) * anchors[:, 2:]
        + anchors[:, :2]
    )
    sizes = (
        np.exp(locations[:, 2:] * float(params.get("size_variance", 0.2)))
        * anchors[:, 2:]
    )
    boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1)
    # Upstream hard_nms selects the highest scores from a candidate pool of 200.
    order = scores.argsort()[-int(params.get("candidate_size", 200)) :]
    keep = []
    threshold = float(params["iou_thres"] if iou_thres is None else iou_thres)
    while len(order):
        current = order[-1]
        keep.append(current)
        order = order[:-1]
        if not len(order):
            break
        overlap = np.maximum(
            0,
            np.minimum(boxes[order, 2:], boxes[current, 2:])
            - np.maximum(boxes[order, :2], boxes[current, :2]),
        )
        intersection = overlap.prod(axis=1)
        area = np.maximum(0, boxes[order, 2:] - boxes[order, :2]).prod(axis=1)
        current_area = np.maximum(0, boxes[current, 2:] - boxes[current, :2]).prod()
        order = order[
            intersection / (area + current_area - intersection + 1e-5) <= threshold
        ]
    keep = np.asarray(keep, dtype=np.int64)
    original_height, original_width = geometry["original_size"]
    return boxes[keep] * np.asarray(
        [original_width, original_height, original_width, original_height],
        dtype=np.float32,
    ), scores[keep]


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
