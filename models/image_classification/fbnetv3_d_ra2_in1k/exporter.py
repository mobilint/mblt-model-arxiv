"""Export a timm ImageNet classifier from its pinned Hugging Face checkpoint to ONNX.

The contract names the timm network and its checkpoint separately:
`export.architecture` is the timm model name (`<architecture>.<pretrained tag>`),
`export.weights` the Hub `model.safetensors` URL at a fixed 40-hex revision, and
`export.checkpoint_sha256` that file's SHA-256. The file is downloaded from that URL, or
read from `--weights <local file>`, and used only after its bytes match the digest. timm
never downloads anything itself. The network is exported with the static
[1, 3, H, W] -> [1, 1000] shapes the contract declares.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from package_common import PackageError, import_optional, sha256_file

TIMM_RELEASE = "1.0.14"
TORCH_RELEASE = "2.7.1"
HUB_CHECKPOINT_URL = re.compile(
    r"^https://huggingface\.co/timm/(?P<timm_name>[A-Za-z0-9_.-]+)"
    r"/resolve/(?P<revision>[0-9a-f]{40})/model\.safetensors$"
)
DOWNLOAD_TIMEOUT_SECONDS = 60
DOWNLOAD_ATTEMPTS = 2


def pinned_timm_name(customer_contract: dict[str, Any]) -> str:
    """Return the timm model name once the contract's checkpoint identity is complete."""
    export = customer_contract["export"]
    pinned = HUB_CHECKPOINT_URL.match(str(export.get("weights", "")))
    digest = export.get("checkpoint_sha256")
    if (
        pinned is None
        or export.get("architecture") != pinned["timm_name"]
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise PackageError(
            "the contract must pin a timm Hub model.safetensors URL at a 40-hex revision, "
            "the matching architecture name and the checkpoint SHA-256"
        )
    return pinned["timm_name"]


def _download(url: str, destination: Path) -> None:
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with (
                urllib.request.urlopen(
                    url, timeout=DOWNLOAD_TIMEOUT_SECONDS
                ) as response,
                destination.open("wb") as output,
            ):
                shutil.copyfileobj(response, output, 1024 * 1024)
            return
        except OSError as error:
            destination.unlink(missing_ok=True)
            if attempt + 1 == DOWNLOAD_ATTEMPTS:
                raise PackageError(
                    f"could not download {url} after {DOWNLOAD_ATTEMPTS} attempts: "
                    f"{error}; provide network access or pass --weights <local file>"
                ) from error


def verified_checkpoint(
    weights: str, customer_contract: dict[str, Any], work: Path
) -> Path:
    """Fetch the declared URL, or take a local file, and return it once its SHA-256 matches."""
    declared_url = customer_contract["export"]["weights"]
    checkpoint = work / "model.safetensors"
    if weights == declared_url:
        _download(declared_url, checkpoint)
    else:
        source = Path(weights)
        if not source.is_file():
            raise PackageError(f"checkpoint file not found: {weights}")
        shutil.copyfile(source, checkpoint)
    if sha256_file(checkpoint) != customer_contract["export"]["checkpoint_sha256"]:
        raise PackageError(
            f"checkpoint SHA-256 differs from the contract's pinned {declared_url}"
        )
    return checkpoint


def _require_pinned_releases(torch, timm) -> None:
    installed = {"torch": torch.__version__.split("+")[0], "timm": timm.__version__}
    if installed != {"torch": TORCH_RELEASE, "timm": TIMM_RELEASE}:
        raise PackageError(
            f"export requires torch {TORCH_RELEASE} and timm {TIMM_RELEASE}, found "
            f"{installed}; install requirements.txt"
        )


def graph_outputs_are_static(onnx_path: Path) -> bool:
    import onnx

    graph = onnx.load(str(onnx_path)).graph
    return all(
        output.type.tensor_type.HasField("shape")
        and all(dim.HasField("dim_value") for dim in output.type.tensor_type.shape.dim)
        for output in graph.output
    )


def non_overridable_initializer_names(graph) -> set[str]:
    """Return only initializer names that runtime graph inputs cannot override."""
    graph_inputs = {graph_input.name for graph_input in graph.input}
    return {
        initializer.name
        for initializer in graph.initializer
        if initializer.name not in graph_inputs
    }


def require_shape_only_pad_widths(
    graph, widths: list[str], argument_label: str = "Pad width"
) -> None:
    """Prove both width values and every upstream activation shape are static."""
    graph_inputs = {graph_input.name: graph_input for graph_input in graph.input}
    constants = non_overridable_initializer_names(graph)
    producers = {name: node for node in graph.node for name in node.output}

    def is_constant(name):
        node = producers.get(name)
        if name in constants:
            return True
        if node is None or node.domain not in ("", "ai.onnx"):
            return False
        if node.op_type == "Identity":
            return is_constant(node.input[0])
        return node.op_type == "Constant" and not node.input

    pure_operations = {
        "Add",
        "Cast",
        "Ceil",
        "Concat",
        "ConstantOfShape",
        "Div",
        "Gather",
        "Mod",
        "Mul",
        "Neg",
        "Reshape",
        "Slice",
        "Squeeze",
        "Sub",
        "Transpose",
        "Unsqueeze",
    }
    shape_preserving_operations = {
        "Cast",
        "Ceil",
        "Clip",
        "Erf",
        "Exp",
        "HardSigmoid",
        "HardSwish",
        "Identity",
        "LayerNormalization",
        "Neg",
        "Relu",
        "Sigmoid",
        "Softmax",
        "Tanh",
    }
    broadcast_operations = {"Add", "Div", "Mod", "Mul", "Sub"}
    shape_argument_operations = {
        "Expand",
        "Pad",
        "Reshape",
        "Slice",
        "Split",
        "Squeeze",
        "Unsqueeze",
    }
    verified_values = set(constants)
    verified_shapes = set(constants)
    visiting = set()

    def verify(name, dependency):
        verified = verified_shapes if dependency == "shape" else verified_values
        if not name or name in verified:
            return
        if name in graph_inputs:
            tensor_type = graph_inputs[name].type.tensor_type
            if (
                dependency != "shape"
                or not tensor_type.HasField("shape")
                or not all(dim.HasField("dim_value") for dim in tensor_type.shape.dim)
            ):
                raise PackageError(
                    f"{argument_label} {name!r} is not provably static shape-only"
                )
            verified.add(name)
            return
        node = producers.get(name)
        key = (dependency, name)
        if node is None or key in visiting or node.domain not in ("", "ai.onnx"):
            raise PackageError(
                f"{argument_label} {name!r} is not provably static shape-only"
            )
        visiting.add(key)
        if is_constant(name):
            pass
        elif dependency == "value":
            if node.op_type == "Shape" and len(node.input) == 1 and node.input[0]:
                verify(node.input[0], "shape")
            elif node.op_type == "Clip":
                if (
                    not 1 <= len(node.input) <= 3
                    or not node.input[0]
                    or node.attribute
                    or any(bound and not is_constant(bound) for bound in node.input[1:])
                ):
                    raise PackageError(
                        f"{argument_label} {name!r} Clip bounds must be constants or omitted"
                    )
                verify(node.input[0], "value")
            elif node.op_type in pure_operations:
                for input_name in node.input:
                    verify(input_name, "value")
            else:
                raise PackageError(
                    f"{argument_label} {name!r} uses unaudited or data-dependent {node.op_type}"
                )
        elif node.op_type in shape_preserving_operations:
            verify(node.input[0], "shape")
        elif node.op_type in broadcast_operations | {
            "Concat",
            "Gather",
            "Gemm",
            "MatMul",
        }:
            for input_name in node.input:
                verify(input_name, "shape")
        elif node.op_type in {
            "AveragePool",
            "BatchNormalization",
            "Conv",
            "InstanceNormalization",
            "MaxPool",
        }:
            verify(node.input[0], "shape")
            if any(not is_constant(value) for value in node.input[1:] if value):
                raise PackageError(
                    f"{argument_label} {name!r} {node.op_type} parameters must be constants"
                )
        elif node.op_type in shape_argument_operations:
            verify(node.input[0], "shape")
            for position, input_name in enumerate(node.input[1:], start=1):
                # Pad's optional fill value changes values, never output shape.
                if node.op_type == "Pad" and position == 2:
                    continue
                verify(input_name, "value")
        elif node.op_type in {"Shape", "Transpose"}:
            verify(node.input[0], "shape")
        elif node.op_type in {"ReduceL2", "ReduceMean"}:
            if any(not is_constant(axes) for axes in node.input[1:] if axes):
                raise PackageError(
                    f"{argument_label} {name!r} {node.op_type} axes must be constants"
                )
            verify(node.input[0], "shape")
        elif node.op_type == "ConstantOfShape":
            verify(node.input[0], "value")
        else:
            raise PackageError(
                f"{argument_label} {name!r} has unaudited or data-dependent shape from {node.op_type}"
            )
        visiting.remove(key)
        verified.add(name)

    for name in widths:
        verify(name, "value")


def fold_computed_shape_arguments(
    onnx_path: Path, op_type: str, argument_label: str
) -> None:
    """Replace the computed second input (Pad widths, Reshape shape) of each `op_type` node.

    An audited dependency check first proves argument values and upstream tensor
    shapes depend only on static graph-input dimensions and constants. One
    ONNXRuntime pass then evaluates them; the
    nodes that computed them are removed without changing the accepted graph.
    """
    import numpy as np
    import onnx
    import onnxruntime
    from onnx import numpy_helper, shape_inference

    model = onnx.load(str(onnx_path))
    graph = model.graph
    constants = non_overridable_initializer_names(graph)
    widths = sorted(
        {
            node.input[1]
            for node in graph.node
            if node.op_type == op_type and node.input[1] not in constants
        }
    )
    if not widths:
        return
    require_shape_only_pad_widths(graph, widths, argument_label)
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, None)
        for name in widths
    )
    session = onnxruntime.InferenceSession(
        probe.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feed = {
        graph_input.name: np.zeros(
            [dim.dim_value for dim in graph_input.type.tensor_type.shape.dim],
            np.float32,
        )
        for graph_input in graph.input
    }
    folded = {name: f"{name}__folded" for name in widths}
    for name, value in zip(widths, session.run(widths, feed)):
        graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, np.int64), name=folded[name])
        )
    for node in graph.node:
        if node.op_type == op_type and node.input[1] in folded:
            node.input[1] = folded[node.input[1]]
    while True:
        used = {name for node in graph.node for name in node.input}
        used |= {output.name for output in graph.output}
        dead = [node for node in graph.node if not set(node.output) & used]
        if not dead:
            break
        for node in dead:
            graph.node.remove(node)
    used = {name for node in graph.node for name in node.input}
    for initializer in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(initializer)
    del graph.value_info[:]
    for output in graph.output:
        output.type.tensor_type.ClearField("shape")
    onnx.save(shape_inference.infer_shapes(model, strict_mode=True), str(onnx_path))


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    timm_name = pinned_timm_name(customer_contract)
    _, channels, height, width = customer_contract["input"]["shape"]
    if (
        channels != 3
        or height != width
        or customer_contract["input"].get("dynamic_axes")
    ):
        raise PackageError("timm-classification.v2 exports a static square RGB input")
    torch = import_optional("torch", "install the packages in requirements.txt")
    timm = import_optional("timm", "install the packages in requirements.txt")
    onnx = import_optional("onnx", "install the packages in requirements.txt")
    safetensors_torch = import_optional(
        "safetensors.torch", "install the packages in requirements.txt"
    ).torch
    _require_pinned_releases(torch, timm)
    import timm_export_forms

    input_name = customer_contract["input"]["name"]
    (logits,) = customer_contract["outputs"]
    with tempfile.TemporaryDirectory(prefix="timm-classification-") as scratch:
        work = Path(scratch)
        state = safetensors_torch.load_file(
            str(verified_checkpoint(weights, customer_contract, work)), device="cpu"
        )
        try:
            network = timm_export_forms.build_imagenet_logits_network(
                timm_name, state, (height, width)
            )
        except (RuntimeError, ValueError) as error:
            raise PackageError(f"cannot build {timm_name}: {error}") from error
        candidate = work / "candidate.onnx"
        with torch.no_grad():
            torch.onnx.export(
                network,
                torch.zeros(1, channels, height, width),
                str(candidate),
                input_names=[input_name],
                output_names=[logits["name"]],
                opset_version=opset,
                dynamic_axes=None,
                dynamo=False,
            )
        if not graph_outputs_are_static(candidate):
            fold_computed_shape_arguments(candidate, "Pad", "Pad width")
        if not graph_outputs_are_static(candidate):
            fold_computed_shape_arguments(candidate, "Reshape", "Reshape shape")
        graph = onnx.load(str(candidate))
        onnx.checker.check_model(graph, full_check=True)
        dims = [
            [dim.dim_value for dim in value.type.tensor_type.shape.dim]
            for value in (*graph.graph.input, *graph.graph.output)
        ]
        if dims != [[1, channels, height, width], list(logits["shape"])]:
            raise PackageError(
                f"exported ONNX shapes {dims} differ from the contract's static "
                f"[1, {channels}, {height}, {width}] -> {logits['shape']}"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, output)
