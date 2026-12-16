"""CenterFace heatmap, box and landmark heads -> upstream face boxes.

Port of Star-Clouds/CenterFace ``prj-python/centerface.py`` at b82ec0c4 (``decode`` and
``nms``): every heatmap cell above the threshold is a candidate (no peak pooling), sized
``exp(scale) * 4`` around its offset cell centre and clipped as upstream does, then
greedy NMS with pixel ``+1`` areas suppresses IoU >= the threshold. Landmarks are
not decoded; the face_detection record carries boxes and scores only.
"""

import numpy as np

STRIDE = 4
HEATMAP_CHANNELS, BOX_CHANNELS, LANDMARK_CHANNELS = 1, 4, 10
HEAD_CHANNELS = (HEATMAP_CHANNELS, BOX_CHANNELS, LANDMARK_CHANNELS)


def channel_first_head(output: np.ndarray) -> np.ndarray:
    """Return one head as ``(C, H, W)`` from CHW or HWC, with or without a batch axis."""
    value = np.asarray(output, dtype=np.float32)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 2:
        return value[None]
    if value.ndim == 3:
        if value.shape[0] in HEAD_CHANNELS and value.shape[2] not in HEAD_CHANNELS:
            return value
        if value.shape[2] in HEAD_CHANNELS and value.shape[0] not in HEAD_CHANNELS:
            return value.transpose(2, 0, 1)
    raise ValueError(f"Unsupported CenterFace output shape {np.shape(output)}")


def suppress_overlaps(
    boxes: np.ndarray, scores: np.ndarray, threshold: float
) -> np.ndarray:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(scores)[::-1]
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for position, index in enumerate(order):
        if suppressed[index]:
            continue
        keep.append(index)
        others = order[position + 1 :]
        width = np.maximum(
            0, np.minimum(x2[index], x2[others]) - np.maximum(x1[index], x1[others]) + 1
        )
        height = np.maximum(
            0, np.minimum(y2[index], y2[others]) - np.maximum(y1[index], y1[others]) + 1
        )
        intersection = width * height
        overlap = intersection / (areas[index] + areas[others] - intersection)
        suppressed[others[overlap >= threshold]] = True
    return np.asarray(keep, dtype=np.int64)


def decode(
    outputs: list[np.ndarray],
    params: dict,
    geometry: dict,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    heads = {}
    for output in outputs:
        head = channel_first_head(output)
        if head.shape[0] in heads:
            raise ValueError("Duplicate CenterFace head")
        heads[head.shape[0]] = head
    if set(heads) != set(HEAD_CHANNELS):
        raise ValueError("CenterFace requires heatmap, box and landmark heads")
    height, width = params["size"]
    heatmap, box = heads[HEATMAP_CHANNELS][0], heads[BOX_CHANNELS]
    grid = (height // STRIDE, width // STRIDE)
    if heatmap.shape != grid or box.shape[1:] != grid:
        raise ValueError(f"CenterFace heads must be {grid} for input {height}x{width}")
    if not np.isfinite(heatmap).all() or not np.isfinite(box).all():
        raise ValueError("Nonfinite CenterFace output")
    threshold = float(params["conf_thres"] if conf_thres is None else conf_thres)
    rows, cols = np.nonzero(heatmap > threshold)
    box_height = np.exp(box[0, rows, cols]) * STRIDE
    box_width = np.exp(box[1, rows, cols]) * STRIDE
    x1 = np.minimum(
        np.maximum(0, (cols + box[3, rows, cols] + 0.5) * STRIDE - box_width / 2),
        width,
    )
    y1 = np.minimum(
        np.maximum(0, (rows + box[2, rows, cols] + 0.5) * STRIDE - box_height / 2),
        height,
    )
    boxes = np.stack(
        (
            x1,
            y1,
            np.minimum(x1 + box_width, width),
            np.minimum(y1 + box_height, height),
        ),
        axis=1,
    ).astype(np.float32)
    scores = heatmap[rows, cols]
    keep = suppress_overlaps(
        boxes,
        scores,
        float(params["iou_thres"] if iou_thres is None else iou_thres),
    )
    original_height, original_width = geometry["original_size"]
    scale = np.asarray(
        [
            width / original_width,
            height / original_height,
            width / original_width,
            height / original_height,
        ],
        dtype=np.float32,
    )
    return boxes[keep] / scale, scores[keep]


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
