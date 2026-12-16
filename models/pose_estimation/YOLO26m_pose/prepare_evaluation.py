"""Reconstruct the recorded evaluation selection from customer-owned originals."""

import argparse
import json
from pathlib import Path

from evaluation_selection import select
from evaluation_verifier import verify_ground_truth
from package_common import BUNDLE_DIR, PackageError, exit_with_package_error, write_json


def evaluation_samples(spec, source):
    inventory = spec["samples"]
    if (
        spec.get("kind") != "evaluation-set-spec"
        or spec.get("schema_version") != 1
        or not inventory
    ):
        raise PackageError("unsupported evaluation inventory")
    keys = [item["key"] for item in inventory]
    if len(set(keys)) != len(keys):
        raise PackageError("duplicate evaluation sample key")
    selected = select(
        {
            "expected_sample_count": len(inventory),
            "selection": {"sample_size": len(inventory), "files": inventory},
        },
        source,
    )
    return [
        {
            "key": item["key"],
            "image": str(row["path"]),
            "image_id": int(item["key"].removeprefix("coco/")),
        }
        for item, row in zip(inventory, selected, strict=True)
    ]


def load_evaluation_manifest(path):
    spec = json.loads((BUNDLE_DIR / "evaluation_spec.json").read_text())
    manifest = json.loads(path.read_text())
    source = Path(manifest["source"])
    samples = evaluation_samples(spec, source)
    try:
        annotation = verify_ground_truth(spec, source)
    except (ValueError, OSError) as error:
        raise PackageError(str(error)) from error
    if manifest != {
        "kind": "evaluation-manifest",
        "schema_version": 1,
        "evaluation_set": spec["evaluation_set"],
        "task": spec["task"],
        "source": str(source),
        "annotation": str(annotation),
        "samples": samples,
    }:
        raise PackageError(
            "evaluation manifest differs from the ordered verified selection"
        )
    return manifest


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--source", required=True, type=Path)
    argument_parser.add_argument(
        "--out", type=Path, default=BUNDLE_DIR / "artifacts/evaluation/manifest.json"
    )
    args = argument_parser.parse_args()
    if args.out.exists():
        raise PackageError(f"refusing to overwrite {args.out}")
    source = args.source.expanduser().resolve()
    spec = json.loads((BUNDLE_DIR / "evaluation_spec.json").read_text())
    samples = evaluation_samples(spec, source)
    try:
        annotation = verify_ground_truth(spec, source)
    except (ValueError, OSError) as error:
        raise PackageError(str(error)) from error
    write_json(
        args.out,
        {
            "kind": "evaluation-manifest",
            "schema_version": 1,
            "evaluation_set": spec["evaluation_set"],
            "task": spec["task"],
            "source": str(source),
            "annotation": str(annotation),
            "samples": samples,
        },
    )
    print(json.dumps({"manifest": str(args.out), "sample_count": len(samples)}))


if __name__ == "__main__":
    exit_with_package_error(main)
