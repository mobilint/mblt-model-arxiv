"""Calibration samples read from the Set's source by the Datasets reader."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from calibration_sample_reader import (
    CalibrationSampleReaderError,
    iter_verified_calibration_samples,
)
from package_common import BUNDLE_DIR, PackageError


def describe_source(spec: dict[str, Any]) -> str:
    return spec["source"]["description"]


def select(spec: dict[str, Any], source: Path) -> Iterator[dict[str, Any]]:
    files = spec["selection"]["files"]
    try:
        for sample in iter_verified_calibration_samples(
            source,
            BUNDLE_DIR / "calibration_spec.json",
            BUNDLE_DIR / "calibration_sample_locations.json",
        ):
            index = sample.selection_index
            if type(index) is not int or not 0 <= index < len(files):
                raise PackageError(
                    "Calibration selection index outside the Set inventory"
                )
            name = files[index]["name"]
            yield {
                "sample_index": index,
                "source": name,
                "file": f"{index:04d}_{Path(name).name}",
                "content": sample.content,
            }
    except (CalibrationSampleReaderError, OSError) as error:
        raise PackageError(
            f"Cannot read the calibration Set source: {error}"
        ) from error
