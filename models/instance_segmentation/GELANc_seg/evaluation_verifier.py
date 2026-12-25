"""Portable COCO semantic ground-truth identity; contains no annotation bytes."""

import hashlib
import json
from pathlib import Path


def coco_semantic_digest(payload, filenames):
    """Undo only set image renaming and image/annotation table ordering."""
    payload = dict(payload)
    images = payload.get("images", [])
    if (
        len(images) != len(filenames)
        or {row["id"] for row in images} != filenames.keys()
    ):
        raise ValueError("annotation images differ from evaluation samples")
    normalized = {}
    for image in images:
        if image.get("file_name") != filenames[image["id"]]:
            raise ValueError("annotation image filename differs")
        normalized[image["id"]] = {
            key: value for key, value in image.items() if key != "file_name"
        }
    payload["images"] = normalized
    if "annotations" in payload:
        rows = payload["annotations"]
        payload["annotations"] = {row["id"]: row for row in rows}
        if len(payload["annotations"]) != len(rows):
            raise ValueError("duplicate annotation ID")
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def verify_ground_truth(spec, source):
    verifier = spec["ground_truth"]
    if verifier["adapter"] != "coco-semantic-v1":
        raise ValueError("unsupported ground truth verifier")
    relative = verifier["source"]
    if relative not in {
        "annotations/instances_val2017.json",
        "annotations/person_keypoints_val2017.json",
    }:
        raise ValueError("unsupported original annotation path")
    # COCO's official layout; also accept the established prepared COCO root.
    path = Path(source) / relative
    if not path.exists():
        path = Path(source) / Path(relative).name
    payload = json.loads(path.read_bytes())
    ids = {int(item["key"].removeprefix("coco/")) for item in spec["samples"]}
    images = payload.get("images", [])
    if len({row["id"] for row in images}) != len(images):
        raise ValueError("duplicate original image ID")
    payload["images"] = [row for row in images if row["id"] in ids]
    payload["annotations"] = [
        row for row in payload.get("annotations", []) if row["image_id"] in ids
    ]
    digest = coco_semantic_digest(payload, {key: f"{key:012d}.jpg" for key in ids})
    if digest != verifier["sha256"]:
        raise ValueError("customer annotation differs from evaluation set ground truth")
    return path
