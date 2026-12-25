#!/usr/bin/env python3
"""Select the calibration images used by compile.py.

Input: --source, a directory of the dataset named in calibration_spec.json, laid out as that
file describes (the customer supplies this data; it is never included in the package).
Output: calibration/<dataset>-<profile>/ with the selected images and a manifest.json. The
selection is deterministic for a given source directory. Prerequisite: a licensed copy of
the dataset; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import calibration_selection
from package_common import (
    PackageError,
    calibration_output,
    exit_with_package_error,
    load_calibration_spec,
    make_staging,
    refuse_overwrite,
    refuse_symlink_components,
    replace_directory,
    sha256_file,
    verify_calibration_directory,
    write_json,
)


def parse_args(spec: dict) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description=__doc__
        + f"\nexpected source layout: {calibration_selection.describe_source(spec)}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    argument_parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help=f"root directory of the {spec['dataset']} data ({spec['source']['description']})",
    )
    argument_parser.add_argument(
        "--output",
        type=Path,
        default=calibration_output(spec),
        help="calibration directory to create (default: %(default)s)",
    )
    argument_parser.add_argument(
        "--force", action="store_true", help="replace an existing calibration directory"
    )
    return argument_parser.parse_args()


def main() -> None:
    spec = load_calibration_spec()
    args = parse_args(spec)
    source = args.source.expanduser().absolute()
    output = args.output.expanduser().absolute()
    refuse_symlink_components(source)
    if not source.is_dir():
        raise PackageError(f"--source directory not found: {source}")
    if (
        source.resolve() == output.resolve()
        or source.resolve() in output.resolve().parents
        or output.resolve() in source.resolve().parents
    ):
        raise PackageError("--output must not overlap --source")
    refuse_overwrite(output, args.force)
    expected = int(spec["expected_sample_count"])
    staging = make_staging(output)
    try:
        by_index = {}
        for ordinal, item in enumerate(calibration_selection.select(spec, source)):
            index = item.get("sample_index", ordinal)
            if index in by_index or not 0 <= index < expected:
                raise PackageError(
                    "Duplicate or out-of-range calibration selection index"
                )
            destination = staging / item["file"]
            if "content" in item:
                destination.write_bytes(item["content"])
                digest = spec["selection"]["files"][index]["sha256"]
            else:
                image = item["path"]
                refuse_symlink_components(image)
                digest = sha256_file(image)
                shutil.copy2(image, destination)
                if sha256_file(destination) != digest:
                    raise PackageError("Calibration source changed while copying")
            record = {
                key: value
                for key, value in item.items()
                if key not in {"path", "content"}
            }
            by_index[index] = {**record, "sha256": digest}
        if len(by_index) != expected:
            raise PackageError(
                f"selected {len(by_index)} images, the profile expects {expected}"
            )
        records = [by_index[index] for index in range(expected)]
        write_json(staging / "calibration_spec.json", spec)
        write_json(
            staging / "manifest.json",
            {
                "calibration_spec_sha256": sha256_file(
                    staging / "calibration_spec.json"
                ),
                "identity": "manifest-relative.v1",
                "dataset": spec["dataset"],
                "profile": spec["profile"],
                "layout": spec["layout"]["adapter"],
                "selection": spec["selection"],
                "sample_count": len(records),
                "samples": records,
            },
        )
        verify_calibration_directory(staging, spec)
        replace_directory(staging, output, force=args.force)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(
        json.dumps(
            {
                "calibration_dir": str(output),
                "sample_count": len(records),
                "manifest": str(output / "manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    exit_with_package_error(main)
