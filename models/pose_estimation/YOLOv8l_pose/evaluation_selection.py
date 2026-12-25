"""Select a Dataset-owned ordered file inventory, verifying every source byte."""

import re
from pathlib import Path
from typing import Any

from package_common import PackageError, refuse_symlink_components, sha256_file

LAYOUT = "flat-directory.v1"
SELECTION = "fixed-files.v1"


def describe_source(spec: dict[str, Any]) -> str:
    return f"a source tree containing the {spec['expected_sample_count']} SHA-256-bound images in calibration_spec.json"


def select(spec: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    files = spec["selection"].get("files") or []
    if (
        len(files) != spec["expected_sample_count"]
        or len(files) != spec["selection"]["sample_size"]
    ):
        raise PackageError("Fixed calibration inventory has the wrong sample count")
    selected = []
    names = set()
    for index, item in enumerate(files):
        name, digest = item.get("name", ""), item.get("sha256", "")
        if (
            not name
            or Path(name).is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or "\\" in name
            or "\x00" in name
            or name in {".", ".."}
            or name in names
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise PackageError(
                "Fixed calibration inventory has an unsafe or duplicate identity"
            )
        path = source / name
        refuse_symlink_components(path)
        if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise PackageError(f"Missing or changed calibration image: {name}")
        names.add(name)
        selected.append(
            {
                "sample_index": index,
                "source": name,
                "file": f"{index:04d}_{Path(name).name}",
                "path": path,
            }
        )
    return selected
