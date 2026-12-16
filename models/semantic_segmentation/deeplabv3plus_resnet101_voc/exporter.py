"""Export a VainF DeepLabV3/DeepLabV3+ release from its pinned upstream source.

The checkpoint is a state dict for VainF/DeepLabV3Plus-Pytorch's ``network.modeling``
builders. The contract's ``checkpoint_sha256`` selects the release URL, builder and class
count; an unknown digest fails before anything is downloaded or loaded. The graph is the
output-stride-16 network with one static ``logits`` output, as the Model recorded it.
"""

from __future__ import annotations

import hashlib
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
UPSTREAM = "VainF/DeepLabV3Plus-Pytorch"
# The revision every VainF DeepLab Model records (source.yaml source_revision).
UPSTREAM_COMMITS = {UPSTREAM: "4e1087de98bc49d55b9239ae92810ef7368660db"}
OUTPUT_STRIDE = 16

_DROPBOX = "https://www.dropbox.com/s"
# Checkpoint SHA-256 (the Model's recorded identity) -> (release URL, download URL,
# network.modeling builder, classes). Google Drive's interstitial is skipped through its
# direct download host.
RELEASES: dict[str, tuple[str, str, str, int]] = {
    "dc90d395bd2d99c8e02e20c82311bc04282d9ca7bbc1b88f4410b7cf29f56a0b": (
        f"{_DROPBOX}/uhksxwfcim3nkpo/best_deeplabv3_mobilenet_voc_os16.pth?dl=1",
        f"{_DROPBOX}/uhksxwfcim3nkpo/best_deeplabv3_mobilenet_voc_os16.pth?dl=1",
        "deeplabv3_mobilenet",
        21,
    ),
    "ab36a2e53bc0a926456a41bc55bf2d12be16d081d9e65018935bf7ea63bd6bc8": (
        f"{_DROPBOX}/3eag5ojccwiexkq/best_deeplabv3_resnet50_voc_os16.pth?dl=1",
        f"{_DROPBOX}/3eag5ojccwiexkq/best_deeplabv3_resnet50_voc_os16.pth?dl=1",
        "deeplabv3_resnet50",
        21,
    ),
    "c0b4e33139b8ecac357a0edc0199375683d644492703ab3df5134fa3fe566f72": (
        f"{_DROPBOX}/vtenndnsrnh4068/best_deeplabv3_resnet101_voc_os16.pth?dl=1",
        f"{_DROPBOX}/vtenndnsrnh4068/best_deeplabv3_resnet101_voc_os16.pth?dl=1",
        "deeplabv3_resnet101",
        21,
    ),
    "9a79e71dfbe569429aa0c9871a8d1207e152192204a71d11963cbd4e9e74f046": (
        f"{_DROPBOX}/0idrhwz6opaj7q4/best_deeplabv3plus_mobilenet_voc_os16.pth?dl=1",
        f"{_DROPBOX}/0idrhwz6opaj7q4/best_deeplabv3plus_mobilenet_voc_os16.pth?dl=1",
        "deeplabv3plus_mobilenet",
        21,
    ),
    "f4f12e7ffdbecb5d8f369c9518d195ab70a16111455d01e01fddef812fae4205": (
        f"{_DROPBOX}/dgxyd3jkyz24voa/best_deeplabv3plus_resnet50_voc_os16.pth?dl=1",
        f"{_DROPBOX}/dgxyd3jkyz24voa/best_deeplabv3plus_resnet50_voc_os16.pth?dl=1",
        "deeplabv3plus_resnet50",
        21,
    ),
    "cae4cc1dd0c66bd3ae5eb36a6f3eb950528f356a7600419cbb0a6d714ff41771": (
        f"{_DROPBOX}/bm3hxe7wmakaqc5/best_deeplabv3plus_resnet101_voc_os16.pth?dl=1",
        f"{_DROPBOX}/bm3hxe7wmakaqc5/best_deeplabv3plus_resnet101_voc_os16.pth?dl=1",
        "deeplabv3plus_resnet101",
        21,
    ),
    "c878c2a817f83df8e027b3245c9f474a78af9f8dc76e90450768197252c5095d": (
        f"{_DROPBOX}/753ojyvsh3vdjol/best_deeplabv3plus_mobilenet_cityscapes_os16.pth?dl=1",
        f"{_DROPBOX}/753ojyvsh3vdjol/best_deeplabv3plus_mobilenet_cityscapes_os16.pth?dl=1",
        "deeplabv3plus_mobilenet",
        19,
    ),
    "8a7057789fdcd00ef9d18d3d5d21975371e67a8b992d32a4c294cc0a50d6dca1": (
        "https://drive.google.com/uc?export=download&id=1t7TC8mxQaFECt4jutdq_NMnWxdm6B-Nb",
        "https://drive.usercontent.google.com/download?id=1t7TC8mxQaFECt4jutdq_NMnWxdm6B-Nb&export=download&confirm=t",
        "deeplabv3plus_resnet101",
        19,
    ),
}


def _release(checkpoint_sha256: str) -> tuple[str, str, str, int]:
    try:
        return RELEASES[checkpoint_sha256]
    except KeyError as error:
        raise ValueError(
            f"No verified VainF release checkpoint with SHA-256 {checkpoint_sha256!r}"
        ) from error


def _verify_checkpoint(path: Path, expected: str) -> None:
    """Verify ordinary file bytes before any model loading."""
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


def _prepare_checkpoint(expected: str, weights: str, directory: Path) -> Path:
    """A verified checkpoint: the local --weights file, or a complete download."""
    release_url, download_url, _, _ = _release(expected)
    if weights != release_url:
        local = Path(weights).expanduser().resolve()
        _verify_checkpoint(local, expected)
        return local
    checkpoint = directory / "checkpoint.pth"
    temporary = directory / ".checkpoint.pth.download"
    try:
        with (
            urllib.request.urlopen(download_url, timeout=120) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        _verify_checkpoint(temporary, expected)
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)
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


def load_checkpoint_state(checkpoint: Path) -> dict[str, Any]:
    """Permit only the release's NumPy best_score scalar, never unrestricted pickle."""
    import numpy as np
    import torch

    with torch.serialization.safe_globals(
        [
            (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype(np.float64)),
        ]
    ):
        return torch.load(checkpoint, map_location="cpu", weights_only=True)


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    from package_common import PackageError, import_optional

    expected = customer_contract["export"]["checkpoint_sha256"]
    release_url, _, _, classes = _release(expected)
    if customer_contract["export"]["weights"] != release_url:
        raise PackageError(
            "VainF contract checkpoint differs from its release identity"
        )
    outputs = customer_contract["outputs"]
    height, width = customer_contract["input"]["shape"][2:]
    if (
        customer_contract["input"]["dynamic_axes"]
        or len(outputs) != 1
        or outputs[0]["semantics"] != "semantic-label-map"
        or outputs[0].get("shape") != [1, classes, height, width]
    ):
        raise PackageError(
            "VainF DeepLab exports one static [1, classes, H, W] logits output"
        )
    import_optional("torch", "install the packages in requirements.txt")
    # Outside the folder: a NAS-owned scratch makes Git refuse the checkout as dubious.
    with tempfile.TemporaryDirectory(prefix="vainf-deeplab-export-") as scratch:
        checkpoint = _prepare_checkpoint(expected, weights, Path(scratch))
        repository = _checkout(UPSTREAM, Path(scratch), output.parent.parent)
        # The child's working directory is the checkout, so ``network`` resolves there.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import json,runpy,sys; runpy.run_path(sys.argv[1])['_export_checkpoint'](json.loads(sys.argv[2]))",
                str(Path(__file__).resolve()),
                json.dumps(
                    {
                        "contract": customer_contract,
                        "checkpoint": str(checkpoint.resolve()),
                        "output": str(output.resolve()),
                        "opset": opset,
                    }
                ),
            ],
            cwd=repository,
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )


def _export_checkpoint(payload: dict[str, Any]) -> None:
    """Run in a clean interpreter whose working directory is the verified checkout."""
    _verify_checkout(Path.cwd(), UPSTREAM)
    customer_contract = payload["contract"]
    expected = customer_contract["export"]["checkpoint_sha256"]
    _, _, builder, classes = _release(expected)
    checkpoint = Path(payload["checkpoint"])
    _verify_checkpoint(checkpoint, expected)
    import torch
    from network import modeling

    model = getattr(modeling, builder)(
        num_classes=classes, output_stride=OUTPUT_STRIDE, pretrained_backbone=False
    )
    state = load_checkpoint_state(checkpoint)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            torch.zeros(customer_contract["input"]["shape"]),
            payload["output"],
            input_names=[customer_contract["input"]["name"]],
            output_names=[customer_contract["outputs"][0]["name"]],
            opset_version=payload["opset"],
            dynamo=False,
        )
