"""Read selected local source bytes, without scanning a shard or staging files."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO


class CalibrationSampleReaderError(ValueError):
    """The source does not reproduce the recorded calibration selection."""


@dataclass(frozen=True)
class VerifiedCalibrationSample:
    selection_index: int
    content: bytes


def _relative_path(root: Path, name: str) -> Path:
    if (
        not isinstance(name, str)
        or any(p in {"", ".", ".."} for p in name.split("/"))
        or "\\" in name
        or "\x00" in name
    ):
        raise CalibrationSampleReaderError(f"unsafe source-relative path: {name!r}")
    path = root
    for part in name.split("/"):
        path /= part
        if path.is_symlink():
            raise CalibrationSampleReaderError(f"symlink in source: {path}")
    return path


def _regular_file(root: Path, name: str) -> Path:
    path = _relative_path(root, name)
    if not stat.S_ISREG(path.stat().st_mode):
        raise CalibrationSampleReaderError(f"not a regular source file: {name}")
    return path


def _span(record: dict, size: int) -> tuple[int, int]:
    offset, length = record["offset_bytes"], record["length_bytes"]
    if (
        type(offset) is not int
        or type(length) is not int
        or offset < 4
        or length <= 0
        or offset + length > size
    ):
        raise CalibrationSampleReaderError("page span outside recorded shard")
    return offset, length


def _read_span(stream: BinaryIO, span: tuple[int, int]) -> bytes:
    offset, length = span
    stream.seek(offset)
    page = stream.read(length)
    if len(page) != length:
        raise CalibrationSampleReaderError("incomplete Parquet page")
    return page


def _dictionary_page(stream, span, cache):
    if span is None:
        raise CalibrationSampleReaderError("missing dictionary page span")
    if span not in cache:
        cache[span] = _read_span(stream, span)
    return cache[span]


def _parquet_samples(source, locations):
    from parquet_image_page import read_indexed_snappy_image_page

    shards = defaultdict(list)
    for name, location in locations.items():
        shards[location["shard_relative_path"]].append((name, location))
    for shard, entries in sorted(shards.items()):
        with _regular_file(source, shard).open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            pages = defaultdict(list)
            metadata = {}
            for name, location in entries:
                if location["shard_size_bytes"] != size:
                    raise CalibrationSampleReaderError(f"shard size differs: {shard}")
                page = _span(location["data_page_span"], size)
                dictionary = location.get("dictionary_page_span")
                dictionary = None if dictionary is None else _span(dictionary, size)
                count, row = (
                    location["data_page_row_count"],
                    location["row_index_in_page"],
                )
                if (
                    type(count) is not int
                    or type(row) is not int
                    or not 0 <= row < count
                ):
                    raise CalibrationSampleReaderError(
                        f"row outside recorded page: {name}"
                    )
                if metadata.setdefault(page, (count, dictionary)) != (
                    count,
                    dictionary,
                ):
                    raise CalibrationSampleReaderError(
                        "conflicting metadata for shared page"
                    )
                pages[page].append((name, row))

            dictionaries = {}
            for page, rows in sorted(pages.items()):
                count, dictionary = metadata[page]

                try:
                    values = read_indexed_snappy_image_page(
                        _read_span(stream, page),
                        count,
                        partial(_dictionary_page, stream, dictionary, dictionaries),
                    )
                except Exception as error:
                    raise CalibrationSampleReaderError(
                        f"cannot decode {shard} at {page}: {error}"
                    ) from error
                for name, row in rows:
                    yield name, values[row]


def _one_root(source, alternatives):
    roots = [
        source if directory in {"", "."} else _relative_path(source, directory)
        for directory in alternatives
    ]
    roots = [root for root in roots if root.is_dir()]
    if len(roots) != 1:
        raise CalibrationSampleReaderError(
            f"{source} must hold exactly one of {alternatives}"
        )
    return roots[0]


def _image_samples(source, locations, alternatives):
    root = _one_root(source, alternatives)
    for name, location in locations.items():
        yield (
            name,
            _regular_file(root, location["image_relative_path"]).read_bytes(),
        )


def _h5_rgb_png_samples(source, locations, alternatives):
    """Re-encode each member's uint8 RGB[C,H,W] as Pillow's default lossless PNG."""
    import h5py
    import numpy
    from PIL import Image

    root = _one_root(source, alternatives)
    for name, location in locations.items():
        path = _regular_file(root, location["h5_relative_path"])
        with h5py.File(path, "r") as member:
            rgb = numpy.asarray(member["rgb"])
        if rgb.dtype != numpy.uint8 or rgb.ndim != 3 or rgb.shape[0] != 3:
            raise CalibrationSampleReaderError(f"not a uint8 RGB[C,H,W] member: {name}")
        pixels = numpy.ascontiguousarray(rgb.transpose(1, 2, 0))
        if (
            hashlib.sha256(pixels.tobytes()).hexdigest()
            != (location["decoded_rgb_sha256"])
        ):
            raise CalibrationSampleReaderError(
                f"source pixels differ from the Set record: {name}"
            )
        encoded = io.BytesIO()
        Image.fromarray(pixels, "RGB").save(encoded, format="PNG")
        yield name, encoded.getvalue()


def iter_verified_calibration_samples(
    source_dir: Path,
    calibration_spec_path: Path,
    sample_locations_path: Path,
) -> Iterator[VerifiedCalibrationSample]:
    try:
        spec = json.loads(calibration_spec_path.read_bytes())
        table = json.loads(sample_locations_path.read_bytes())
        if (table["kind"], table["schema_version"]) != (
            "calibration-sample-locations",
            1,
        ) or table["set_id"] != f"{spec['dataset']}/{spec['profile']}":
            raise CalibrationSampleReaderError(
                "location table does not identify the calibration Set"
            )
        selection = spec["selection"]
        if selection["adapter"] != "fixed-files.v1":
            raise CalibrationSampleReaderError(
                "expected a fixed-files calibration selection"
            )
        files = selection["files"]
        expected = {item["name"]: (i, item["sha256"]) for i, item in enumerate(files)}
        locations = table["locations_by_name"]
        if (
            not files
            or len(expected) != len(files)
            or expected.keys() != locations.keys()
        ):
            raise CalibrationSampleReaderError(
                "location names differ from the selected files"
            )
        source = source_dir.resolve(strict=True)
        if table["source_format"] == "image-files":
            samples = _image_samples(
                source, locations, table["allowed_image_root_relative_paths"]
            )
        elif table["source_format"] == "h5-rgb-png":
            samples = _h5_rgb_png_samples(
                source, locations, table["allowed_image_root_relative_paths"]
            )
        elif table["source_format"] == "parquet-pages":
            samples = _parquet_samples(source, locations)
        else:
            raise CalibrationSampleReaderError("unsupported source format")
        for name, data in samples:
            index, digest = expected[name]
            if hashlib.sha256(data).hexdigest() != digest:
                raise CalibrationSampleReaderError(
                    f"source bytes differ from the Set record: {name}"
                )
            yield VerifiedCalibrationSample(index, data)
    except CalibrationSampleReaderError:
        raise
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
    ) as error:
        raise CalibrationSampleReaderError(str(error)) from error
