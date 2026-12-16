"""Shared helpers for the four package entry points.

Everything here is plain Python and NumPy. The package is self-contained: the contract files
beside this module describe the model, and every default output lands under `artifacts/`
or `calibration/` inside the package directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import sys
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BUNDLE_DIR / "artifacts"
CALIBRATION_DIR = BUNDLE_DIR / "calibration"
CONTRACT_FILE = BUNDLE_DIR / "model_contract.json"
CALIBRATION_SPEC_FILE = BUNDLE_DIR / "calibration_spec.json"
COMPILE_CONFIG_FILE = BUNDLE_DIR / "compile_config.json"
EXIT_USAGE = 2


class PackageError(Exception):
    """A user-facing failure: the message says what is missing and what to do next."""


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PackageError(
            f"package file is missing: {path.name}; unpack the complete package"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PackageError(f"{path.name} is not a JSON object")
    return payload


def load_contract() -> dict[str, Any]:
    return load_json(CONTRACT_FILE)


def load_calibration_spec() -> dict[str, Any]:
    return load_json(CALIBRATION_SPEC_FILE)


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_path(customer_contract: dict[str, Any], suffix: str) -> Path:
    return ARTIFACTS_DIR / f"{customer_contract['model']}.{suffix}"


def calibration_output(spec: dict[str, Any]) -> Path:
    return CALIBRATION_DIR / f"{spec['dataset']}-{spec['profile']}"


def require_file(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise PackageError(f"{path} does not exist; {hint}")
    return path


def refuse_overwrite(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise PackageError(f"{path} already exists; pass --force to replace it")


def refuse_calibration_output_overlap(destination: Path, calibration: Path) -> None:
    """No SDK output or sidecar may mutate the verified input bundle."""
    resolved = destination.expanduser().resolve()
    bundle = calibration.resolve()
    if resolved == bundle or bundle in resolved.parents:
        raise PackageError("Compiler output must not overlap the calibration bundle")
    try:
        if resolved.exists():
            target = resolved.stat()
            identity = (target.st_dev, target.st_ino)
            for path in bundle.rglob("*"):
                entry = path.lstat()
                if (
                    stat.S_ISREG(entry.st_mode)
                    and (entry.st_dev, entry.st_ino) == identity
                ):
                    raise PackageError(
                        "Compiler output must not overlap a calibration bundle inode"
                    )
    except OSError as error:
        raise PackageError(
            f"Cannot verify compiler output isolation: {error}"
        ) from error


def refuse_symlink_components(path: Path) -> None:
    """Check the lexical traversal before canonicalizing; parent components are valid."""
    current = Path(path.anchor)
    try:
        for component in path.parts[1:]:
            current = current / component
            if stat.S_ISLNK(current.lstat().st_mode):
                raise PackageError("Calibration source paths must not contain symlinks")
    except OSError as error:
        raise PackageError(
            f"Cannot inspect calibration source path: {error}"
        ) from error


def import_optional(module: str, hint: str) -> Any:
    """Import a customer-supplied dependency or explain how to obtain it."""
    try:
        return __import__(module)
    except ImportError as error:
        raise PackageError(
            f"the Python package {module!r} is not installed; {hint}"
        ) from error


def replace_directory(staging: Path, output: Path, *, force: bool = False) -> None:
    """Publish a verified bundle with writer exclusion and rollback on rename failure."""
    lock = output.with_name(f".{output.name}.publish-lock")
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise PackageError("Calibration publication already in progress") from error
    backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex}")
    try:
        if output.is_symlink() or (output.exists() and not output.is_dir()):
            raise PackageError("Calibration output must be a regular directory")
        refuse_overwrite(output, force)
        if output.exists():
            output.replace(backup)
        try:
            staging.replace(output)
        except BaseException:
            if backup.exists() and not output.exists():
                backup.replace(output)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        lock.rmdir()


def make_staging(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}-{uuid.uuid4().hex}-staging-", dir=output.parent
        )
    )


def exit_with_package_error(cli_main: Callable[[], None]) -> None:
    """Run a customer CLI and report PackageError as a one-line usage failure."""
    try:
        cli_main()
    except PackageError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE) from None


def verify_calibration_directory(
    directory: Path, spec: dict[str, Any], *, allow_legacy: bool = False
) -> list[dict[str, Any]]:
    """Bind !467 file/source/sha256 records to the saved profile before SDK calls.

    ``file`` is relative to manifest.json's parent; ``source`` remains the Dataset
    selection identity, not a path to resolve on the customer's machine.
    """
    try:
        manifest_path = directory / "manifest.json"
        saved_path = directory / "calibration_spec.json"
        if (
            directory.is_symlink()
            or manifest_path.is_symlink()
            or saved_path.is_symlink()
        ):
            raise PackageError("Calibration bundle metadata must not be symlinks")
        manifest = load_json(manifest_path)
        legacy = "identity" not in manifest and allow_legacy and not saved_path.exists()
        if not legacy:
            saved = load_json(saved_path)
            if saved != spec or manifest.get("calibration_spec_sha256") != sha256_file(
                saved_path
            ):
                raise PackageError(
                    "Calibration bundle specification differs from saved profile"
                )
            for key, value in {
                "dataset": spec["dataset"],
                "profile": spec["profile"],
                "layout": spec["layout"]["adapter"],
                "selection": spec["selection"],
                "sample_count": spec["expected_sample_count"],
                "identity": "manifest-relative.v1",
            }.items():
                if manifest.get(key) != value:
                    raise PackageError(
                        "Calibration manifest differs from saved profile"
                    )
        samples = manifest.get("samples")
        expected = spec["expected_sample_count"]
        if (
            type(expected) is not int
            or expected <= 0
            or not isinstance(samples, list)
            or len(samples) != expected
        ):
            raise PackageError("Calibration manifest inventory differs from profile")
        if legacy:
            suffixes = {suffix.lower() for suffix in spec["layout"]["image_suffixes"]}
            if (
                sum(
                    p.is_file() and p.suffix.lower() in suffixes
                    for p in directory.iterdir()
                )
                != expected
            ):
                raise PackageError(
                    "Calibration image count differs from legacy profile"
                )
        fixed = spec["selection"].get("files")
        if (
            not legacy
            and spec["selection"]["adapter"] == "fixed-files.v1"
            and (
                not isinstance(fixed, list)
                or len(fixed) != expected
                or spec["selection"].get("sample_size") != expected
            )
        ):
            raise PackageError("Fixed calibration profile inventory differs")
        names = set()
        sources = set()
        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise PackageError("Calibration sample must be an object")
            name = sample.get("file", "")
            source = sample.get("source", "")
            if (
                not isinstance(name, str)
                or not name
                or name in {".", ".."}
                or any(c in name for c in ("/", "\\", "\x00"))
                or name in names
            ):
                raise PackageError("Unsafe or duplicate calibration image")
            if (
                not isinstance(source, str)
                or not source
                or source in sources
                or Path(source).is_absolute()
                or ".." in Path(source).parts
                or any(c in source for c in ("\\", "\x00"))
            ):
                raise PackageError("Calibration ordered source identity differs")
            if legacy:
                if not isinstance(fixed, list) or len(fixed) != expected:
                    raise PackageError(
                        "Preprocessed calibration requires a fixed image inventory"
                    )
            elif spec["selection"]["adapter"] == "one-per-class.v1":
                label = spec["layout"]["classes"][index]
                if (
                    sample.get("class_index") != index
                    or sample.get("class") != label
                    or Path(source).parent.as_posix() != label
                    or name != f"{index:04d}_{label}_{Path(source).name}"
                ):
                    raise PackageError("Calibration ordered class identity differs")
            elif (
                sample.get("sample_index") != index
                or name != f"{index:04d}_{Path(source).name}"
                or (
                    spec["selection"]["adapter"] != "fixed-files.v1"
                    and Path(source).name != source
                )
            ):
                raise PackageError("Calibration ordered source identity differs")
            names.add(name)
            sources.add(source)
            image = manifest_path.parent / name
            if (
                image.is_symlink()
                or not image.is_file()
                or sha256_file(image) != sample.get("sha256")
            ):
                raise PackageError("Calibration bytes differ from manifest")
            if image.suffix.lower() not in {
                x.lower() for x in spec["layout"]["image_suffixes"]
            }:
                raise PackageError("Calibration image suffix differs from profile")
            if fixed is not None:
                identity = fixed[index]
                if (
                    not isinstance(identity, dict)
                    or source != identity["name"]
                    or sample.get("sha256") != identity["sha256"]
                ):
                    raise PackageError(
                        "Calibration ordered fixed inventory differs from profile"
                    )
        if not legacy and {p.name for p in directory.iterdir()} != names | {
            "manifest.json",
            "calibration_spec.json",
        }:
            raise PackageError("Calibration bundle contains unrecorded files")
        return samples
    except (KeyError, IndexError, TypeError, ValueError, OSError) as error:
        raise PackageError(f"Invalid calibration bundle: {error}") from error
