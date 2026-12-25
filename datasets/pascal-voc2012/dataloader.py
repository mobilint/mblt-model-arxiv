"""Official VOC2012 validation pairs, independent of COCO-derived labels."""

import re
from pathlib import Path

VALIDATION_COUNT = 1449


def validation_samples(root: Path):
    ids = (root / "ImageSets/Segmentation/val.txt").read_text().split()
    if len(ids) != VALIDATION_COUNT or len(set(ids)) != len(ids):
        raise ValueError("VOC2012 requires exactly 1449 unique validation IDs")
    if any(re.fullmatch(r"[A-Za-z0-9_]+", key) is None for key in ids):
        raise ValueError("Unsafe VOC image ID")
    pairs = [
        (root / "JPEGImages" / f"{key}.jpg", root / "SegmentationClass" / f"{key}.png")
        for key in ids
    ]
    for image, target in pairs:
        if not image.is_file() or not target.is_file():
            raise FileNotFoundError(f"Missing official VOC pair: {image} / {target}")
    return pairs


def samples(task: str, data_path: Path) -> list[dict]:
    """The validation samples in scoring order, as `{"image", "image_id"}` records."""
    if task != "semantic_segmentation":
        raise ValueError(f"Unsupported VOC task: {task}")
    return [
        {"image": str(image), "image_id": image_id}
        for image_id, (image, _) in enumerate(validation_samples(data_path))
    ]
