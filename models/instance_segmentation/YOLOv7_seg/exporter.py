"""Export YOLOv7-seg's raw anchor heads and prototypes from its pinned upstream source.

The checkpoint is a pickled model object whose classes live in the ``seg`` package of
WongKinYiu/yolov7's ``u7`` branch. The ONNX graph returns ISegment's three undecoded
anchor heads and its prototype map, not the in-graph decode: with the decode, qbcompiler
moves the box and class sigmoid onto the NPU and the MXQ no longer returns the raw head
that the anchor decoder reads.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

UPSTREAM_CHECKOUT_ENV = "MOBILINT_UPSTREAM_CHECKOUT"
# The u7 branch commit the YOLOv7-seg record was exported from (source.yaml revision).
UPSTREAM_COMMITS = {"WongKinYiu/yolov7": "44f30af0daccb1a3baecc5d80eae22948516c579"}
UPSTREAM = "WongKinYiu/yolov7"
SEGMENTATION_PACKAGE_DIR = "seg"

# SHA-256 measured from the official release URL; unknown declarations fail before loading.
CHECKPOINTS: dict[str, tuple[str, str]] = {
    "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-seg.pt": (
        "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-seg.pt",
        "28b671a62f5d926263cb43636a30e5db384de7f7059e262dfe4d4617a1f05fed",
    ),
}


def _checkpoint_spec(declared: str) -> tuple[str, str]:
    try:
        return CHECKPOINTS[declared]
    except KeyError as error:
        raise ValueError(f"No verified release checkpoint for {declared!r}") from error


def _reject_checkpoint_symlinks(path: Path) -> None:
    absolute = path.absolute()
    if any(item.is_symlink() for item in (absolute, *absolute.parents)):
        raise ValueError(f"Checkpoint path must not contain symlinks: {path}")


def _verify_checkpoint(path: Path, declared: str) -> None:
    """Verify ordinary file bytes before permitting pickle-backed model loading."""
    _, expected = _checkpoint_spec(declared)
    _reject_checkpoint_symlinks(path)
    digest = hashlib.sha256()
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"Checkpoint is not a regular file: {path}")
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except OSError as error:
        raise ValueError(f"Cannot read verified checkpoint: {path}") from error
    if digest.hexdigest() != expected:
        raise ValueError(
            f"Checkpoint SHA-256 differs from the declared release: {path}"
        )


def _download_checkpoint(path: Path, declared: str) -> None:
    """Publish only complete hash-verified downloads; retain no partial cache."""
    url, _ = _checkpoint_spec(declared)
    _reject_checkpoint_symlinks(path)
    if path.exists() or path.is_symlink():
        _verify_checkpoint(path, declared)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".download", delete=False
        ) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(url, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        _verify_checkpoint(temporary, declared)
        # A second downloader may have completed while this request was in flight.
        if path.exists() or path.is_symlink():
            _verify_checkpoint(path, declared)
        else:
            os.replace(temporary, path)
        _verify_checkpoint(path, declared)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _prepare_checkpoint(declared: str, weights: str, artifacts: Path) -> Path:
    url, _ = _checkpoint_spec(declared)
    local = Path(weights)
    if weights != declared or (
        not weights.startswith("https://") and (local.exists() or local.is_symlink())
    ):
        _verify_checkpoint(local, declared)
        return local
    checkpoint = artifacts / Path(url).name
    _download_checkpoint(checkpoint, declared)
    return checkpoint


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"},
    ).stdout.strip()


def _verify_tracked_files(repository: Path, commit: str) -> None:
    """Compare real bytes and types to the commit, never the mutable Git index."""
    tree = subprocess.run(
        ["git", "-C", str(repository), "ls-tree", "-rz", "--full-tree", commit],
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"},
    ).stdout
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, relative = entry.split(b"\t", 1)
        mode, kind, expected = metadata.split()
        path = repository / os.fsdecode(relative)
        for parent in path.relative_to(repository).parents:
            if (repository / parent).is_symlink():
                raise ValueError(f"Upstream source directory is a symlink: {parent}")
        try:
            actual = path.lstat()
            if kind != b"blob":
                raise ValueError(f"Unsupported upstream tree entry: {path}")
            if mode == b"120000" and stat.S_ISLNK(actual.st_mode):
                content = os.fsencode(os.readlink(path))
            elif mode in (b"100644", b"100755") and stat.S_ISREG(actual.st_mode):
                if bool(actual.st_mode & stat.S_IXUSR) != (mode == b"100755"):
                    raise ValueError(
                        f"Upstream source mode differs from pinned tree: {path}"
                    )
                content = path.read_bytes()
            else:
                raise ValueError(
                    f"Upstream source type differs from pinned tree: {path}"
                )
        except OSError as error:
            raise ValueError(f"Cannot read pinned upstream source: {path}") from error
        blob = b"blob " + str(len(content)).encode("ascii") + b"\0" + content
        if (
            hashlib.sha1(blob, usedforsecurity=False).hexdigest().encode("ascii")
            != expected
        ):
            raise ValueError(f"Upstream source bytes differ from pinned tree: {path}")


def _verify_checkout(repository: Path, upstream: str) -> None:
    """Refuse a replaced, stale, modified or shadowed cached source tree."""
    expected_url = f"https://github.com/{upstream}.git"
    if (
        repository.is_symlink()
        or not (repository / ".git").is_dir()
        or (repository / ".git").is_symlink()
    ):
        raise ValueError(
            f"Upstream checkout is not an owned Git directory: {repository}"
        )
    if (
        Path(_git(repository, "rev-parse", "--show-toplevel")).resolve()
        != repository.resolve()
    ):
        raise ValueError(f"Upstream checkout root differs from {repository}")
    if _git(repository, "remote", "get-url", "origin") != expected_url:
        raise ValueError(f"Upstream checkout origin must be {expected_url}")
    if _git(repository, "rev-parse", "HEAD") != UPSTREAM_COMMITS[upstream]:
        raise ValueError(f"Upstream checkout HEAD must be {UPSTREAM_COMMITS[upstream]}")
    _verify_tracked_files(repository, UPSTREAM_COMMITS[upstream])
    # Ignored Python files can shadow imports just like untracked files.
    if _git(repository, "status", "--porcelain", "--untracked-files=all", "--ignored"):
        raise ValueError(
            f"Upstream checkout is not clean: {repository}; use a fresh artifact directory"
        )


def _prepare_checkout(repository: Path, upstream: str) -> None:
    if not repository.exists() and not repository.is_symlink():
        repository.mkdir(parents=True)
        _git(repository, "init")
        _git(
            repository, "remote", "add", "origin", f"https://github.com/{upstream}.git"
        )
        _git(repository, "fetch", "--depth", "1", "origin", UPSTREAM_COMMITS[upstream])
        _git(repository, "checkout", "--detach", UPSTREAM_COMMITS[upstream])
    _verify_checkout(repository, upstream)


def _checkout(upstream: str, scratch: Path, model_dir: Path) -> Path:
    """A verified checkout of the pinned upstream commit, outside the Model folder.

    By default a fresh one in *scratch* (removed with it). Offline, the directory named by
    MOBILINT_UPSTREAM_CHECKOUT is used after the same verification and is never removed.
    """
    supplied = os.environ.get(UPSTREAM_CHECKOUT_ENV)
    if supplied:
        repository = Path(supplied).resolve()
        if (
            repository == model_dir.resolve()
            or model_dir.resolve() in repository.parents
        ):
            raise ValueError(
                f"{UPSTREAM_CHECKOUT_ENV} must point outside the Model folder: {repository}"
            )
        _verify_checkout(repository, upstream)
        return repository
    repository = scratch / "upstream"
    try:
        _prepare_checkout(repository, upstream)
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Fetching pinned upstream source {upstream}@{UPSTREAM_COMMITS[upstream]} needs "
            f"network access; offline, set {UPSTREAM_CHECKOUT_ENV} to a clean checkout of "
            f"https://github.com/{upstream}.git at that commit"
        ) from error
    return repository


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    from package_common import ARTIFACTS_DIR

    declared_weights = customer_contract["export"]["weights"]
    _checkpoint_spec(declared_weights)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = _prepare_checkpoint(declared_weights, weights, ARTIFACTS_DIR)
    # Upstream source is scratch for this export only: artifacts/ keeps data, never Python.
    with tempfile.TemporaryDirectory(prefix="mobilint-upstream-") as scratch:
        repository = _checkout(UPSTREAM, Path(scratch), ARTIFACTS_DIR.parent)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import json,runpy,sys; runpy.run_path(sys.argv[1])['_export_checkpoint'](json.loads(sys.argv[2]))",
                str(Path(__file__).resolve()),
                json.dumps(
                    {
                        "contract": customer_contract,
                        "weights": str(checkpoint.resolve()),
                        "output": str(output.resolve()),
                        "opset": opset,
                    }
                ),
            ],
            # The checkpoint unpickles ``models.yolo`` and ``utils`` from the seg package.
            cwd=repository / SEGMENTATION_PACKAGE_DIR,
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )


def _raw_segmentation_heads(model: Any) -> Any:
    """Wrap the model so it returns ISegment's raw heads and prototypes, undecoded.

    ISegment returns raw heads in training mode; ``train`` keeps the head there while the
    rest of the network is in eval mode.
    """
    import torch

    class RawSegmentationHeads(torch.nn.Module):
        def __init__(self, segmentation_model: torch.nn.Module) -> None:
            super().__init__()
            self.model = segmentation_model

        def train(self, mode: bool = True) -> RawSegmentationHeads:
            super().train(mode)
            self.model.model[-1].training = True
            return self

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            heads, prototypes = self.model(images)
            return (*heads, prototypes)

    return RawSegmentationHeads(model)


def _export_checkpoint(payload: dict[str, Any]) -> None:
    """Run in a clean interpreter whose working directory is the checkout's seg package."""
    _verify_checkout(Path.cwd().parent, UPSTREAM)
    checkpoint = Path(payload["weights"])
    _verify_checkpoint(checkpoint, payload["contract"]["export"]["weights"])
    import torch

    # Upstream YOLO releases contain Python model objects, not state_dict-only files.
    checkpoint_object = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = (
        (checkpoint_object.get("ema") or checkpoint_object.get("model"))
        if isinstance(checkpoint_object, dict)
        else checkpoint_object
    )
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Unsupported model object in {checkpoint}")
    model = model.float()
    if hasattr(model, "fuse"):
        model = model.fuse()
    for module in model.modules():
        if hasattr(module, "export"):
            module.export = True
    _export_model(
        _raw_segmentation_heads(model.eval()),
        payload["contract"],
        Path(payload["output"]),
        payload["opset"],
    )


def _export_model(
    model: Any, customer_contract: dict[str, Any], output: Path, opset: int
) -> None:
    import torch

    model = model.cpu().eval()
    example = torch.zeros(customer_contract["input"]["shape"], dtype=torch.float32)
    # The probe caches anchor grids; no_grad keeps them reusable by the ONNX trace.
    with torch.no_grad():
        result = model(example)
    names = [f"output{i}" for i in range(len(result))]
    input_name = customer_contract["input"]["name"]
    axes = {name: {0: "batch"} for name in [input_name, *names]}
    kwargs = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    torch.onnx.export(
        model,
        (example,),
        str(output),
        input_names=[input_name],
        output_names=names,
        dynamic_axes=axes,
        opset_version=opset,
        **kwargs,
    )
