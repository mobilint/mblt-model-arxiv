"""VOC21 mIoU under the published resize-short-edge/center-crop513 protocol."""

import io
from collections.abc import Iterable, Sequence

import numpy as np
from PIL import Image

from semantic import (
    SemanticMetric,
    artifact_records,
    decode_label_mask,
)

from dataloader import validation_samples


def _center_crop513_target(image):
    width, height = image.size
    size = (
        (513, int(513 * height / width))
        if width <= height
        else (int(513 * width / height), 513)
    )
    image = image.resize(size, Image.Resampling.NEAREST)
    left, top = round((size[0] - 513) / 2), round((size[1] - 513) / 2)
    target = np.asarray(image.crop((left, top, left + 513, top + 513)), dtype=np.uint8)
    if not np.all((target < 21) | (target == 255)):
        raise ValueError("VOC mask contains labels outside 0..20 and void255")
    return target


def load_target(path):
    with Image.open(path) as image:
        return _center_crop513_target(image)


def target_from_mask_png(mask_png):
    """Decode a stored class-index PNG exactly as `load_target` reads the file."""
    with Image.open(io.BytesIO(mask_png)) as image:
        return _center_crop513_target(image)


def score_artifact(data_path, artifact):
    ids, records = artifact_records(artifact, "VOC2012")
    pairs = validation_samples(data_path)
    return _score_complete_split(
        ids, records, len(pairs), (load_target(path) for _, path in pairs)
    )


def score_voc2012_artifact_against_masks(mask_pngs: Sequence[bytes], artifact):
    """Score Model labels against stored class-index PNGs in manifest order.

    The masks are consumed only after the artifact's shape is validated.
    """
    ids, records = artifact_records(artifact, "VOC2012")
    return _score_complete_split(
        ids,
        records,
        len(mask_pngs),
        (target_from_mask_png(mask_png) for mask_png in mask_pngs),
    )


def _score_complete_split(ids, records, sample_count: int, targets: Iterable):
    if ids != list(range(sample_count)):
        raise ValueError(
            "VOC score requires the entire official validation split in order"
        )
    metric = SemanticMetric(21)
    for i, target in enumerate(targets):
        prediction = decode_label_mask(records[i].get("mask"), 21)
        if prediction.shape != (513, 513):
            raise ValueError(
                "VOC crop513 protocol requires 513x513 masks; no inferred geometry"
            )
        metric.update(prediction, target)
    matrix = metric.matrix
    intersection = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - intersection
    if not (union > 0).any():
        raise ValueError("VOC evaluation has no valid pixels")
    return {
        "primary": {
            "miou": round(float((intersection[union > 0] / union[union > 0]).mean()), 5)
        },
        "secondary": {
            "pixel_accuracy": round(float(intersection.sum() / matrix.sum()), 5)
        },
        "sample_count": sample_count,
    }
