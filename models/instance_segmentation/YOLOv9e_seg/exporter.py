"""Export a pinned Ultralytics checkpoint with fully static input/output shapes."""

from __future__ import annotations

import contextlib
import inspect
import os
import shutil
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from package_common import PackageError, import_optional, sha256_file

_LEGACY_LOAD_LOCK = threading.Lock()
_LEGACY_LOAD_VARIABLE = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"


@contextlib.contextmanager
def _legacy_checkpoint_load():
    """Hold the process-global Torch override for one export at a time and restore the caller's value."""
    with _LEGACY_LOAD_LOCK:
        prior = os.environ.get(_LEGACY_LOAD_VARIABLE)
        os.environ[_LEGACY_LOAD_VARIABLE] = "1"
        try:
            yield
        finally:
            if prior is None:
                os.environ.pop(_LEGACY_LOAD_VARIABLE, None)
            else:
                os.environ[_LEGACY_LOAD_VARIABLE] = prior


def _declared_signature(
    customer_contract: dict[str, Any],
) -> list[tuple[str, list[int]]]:
    declared_input = customer_contract["input"]
    if declared_input.get("dynamic_axes"):
        raise PackageError("the fixed-graph adapter does not accept dynamic axes")
    tensors = [declared_input, *customer_contract["outputs"]]
    signature = []
    for tensor in tensors:
        shape = tensor.get("shape")
        if not shape or any(type(value) is not int or value <= 0 for value in shape):
            raise PackageError(
                "the fixed-graph adapter requires positive static shapes"
            )
        signature.append((tensor["name"], list(shape)))
    if len(signature) < 2 or len({name for name, _ in signature}) != len(signature):
        raise PackageError(
            "the fixed-graph adapter requires distinct input/output names"
        )
    if len(signature[0][1]) != 4:
        raise PackageError("the fixed-graph adapter requires a rank-4 NCHW input")
    return signature


def validate_fixed_graph(graph, customer_contract: dict[str, Any]) -> None:
    """Check every input/output dimension, including batch, before publication."""
    expected = _declared_signature(customer_contract)
    actual = [
        (
            tensor.name,
            [
                dimension.dim_value if dimension.HasField("dim_value") else None
                for dimension in tensor.type.tensor_type.shape.dim
            ],
        )
        for tensor in [*graph.input, *graph.output]
    ]
    if len(graph.input) != 1 or actual != expected:
        raise PackageError(
            f"exported ONNX signature {actual} differs from fixed contract {expected}"
        )


def _valid_fixed_checkpoint_url(value: Any) -> bool:
    """Validate shipped remote checkpoint identities before optional imports or I/O."""
    if not isinstance(value, str) or any(
        ord(character) <= 32 or ord(character) == 127 for character in value
    ):
        return False
    try:
        parsed = urlsplit(value)
        _ = parsed.port
        return bool(
            parsed.scheme == "https"
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not parsed.fragment
            and not any(character in parsed.netloc for character in "\\%@")
        )
    except ValueError:
        return False


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    signature = _declared_signature(customer_contract)
    expected_sha256 = customer_contract["export"]["checkpoint_sha256"]
    if not _valid_fixed_checkpoint_url(customer_contract["export"]["weights"]):
        raise PackageError(
            "fixed checkpoint identity requires a credential-free HTTPS URL"
        )
    try:
        remote_weights = bool(urlsplit(weights).scheme)
    except ValueError as error:
        raise PackageError("invalid checkpoint URL") from error
    if remote_weights and not _valid_fixed_checkpoint_url(weights):
        raise PackageError("checkpoint URL requires a credential-free HTTPS authority")
    if opset != customer_contract["export"]["opset"]:
        raise PackageError("opset must match the fixed export contract")
    torch = import_optional("torch", "install the packages in requirements.txt")
    ultralytics = import_optional(
        "ultralytics",
        "install requirements.txt; the upstream Ultralytics license is AGPL-3.0",
    )
    onnx = import_optional("onnx", "install the packages in requirements.txt")
    # Keep checkpoint copies, TorchScript and partial ONNX beside local scratch,
    # never beside a caller-supplied checkpoint or the published output.
    with tempfile.TemporaryDirectory(prefix="ultralytics-fixed-") as scratch:
        work = Path(scratch)
        checkpoint = work / "checkpoint.pt"
        if remote_weights:
            urllib.request.urlretrieve(weights, checkpoint)
        else:
            source = Path(weights)
            if not source.is_file():
                raise PackageError(f"checkpoint file not found: {weights}")
            shutil.copyfile(source, checkpoint)
        if sha256_file(checkpoint) != expected_sha256:
            raise PackageError(
                "checkpoint SHA-256 differs from the fixed export contract"
            )
        # This legacy serialization is trusted only after its declared bytes match.
        with _legacy_checkpoint_load():
            yolo = ultralytics.YOLO(str(checkpoint))
            batch, channels, height, width = signature[0][1]
            torchscript = Path(
                yolo.export(
                    format="torchscript",
                    imgsz=(height, width),
                    batch=batch,
                    device="cpu",
                    nms=False,
                )
            )
            model = torch.jit.load(str(torchscript), map_location="cpu").eval()
            example = torch.zeros(batch, channels, height, width, dtype=torch.float32)
            with torch.no_grad():
                result = model(example)
            output_count = len(result) if isinstance(result, (tuple, list)) else 1
            if output_count != len(signature) - 1:
                raise PackageError(
                    "checkpoint output count differs from fixed contract"
                )
            kwargs: dict[str, Any] = {}
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                kwargs["dynamo"] = False
            candidate = work / "candidate.onnx"
            torch.onnx.export(
                model,
                (example,),
                str(candidate),
                input_names=[signature[0][0]],
                output_names=[name for name, _ in signature[1:]],
                dynamic_axes=None,
                opset_version=opset,
                **kwargs,
            )
            graph = onnx.load(str(candidate))
            onnx.checker.check_model(graph)
            validate_fixed_graph(graph.graph, customer_contract)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, output)
