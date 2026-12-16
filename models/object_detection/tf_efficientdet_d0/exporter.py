"""Export pinned rwightman EfficientDet raw heads with recorded rank-four BiFPN fusion."""

from __future__ import annotations

import hashlib
import inspect
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import onnx
import torch
from effdet.efficientdet import FpnCombine
from effdet.factory import create_model
from efficientdet_checkpoint import CHECKPOINTS


class _ExportFpnCombine(torch.nn.Module):
    """Keep BiFPN fusion rank-four and freeze eval-time attention coefficients."""

    def __init__(self, source: FpnCombine) -> None:
        super().__init__()
        self.inputs_offsets = source.inputs_offsets
        self.resample = source.resample
        with torch.no_grad():
            if source.weight_method == "fastattn":
                weights = torch.relu(source.edge_weights.detach())
                weights = weights / (weights.sum() + 0.0001)
            elif source.weight_method == "attn":
                weights = torch.softmax(source.edge_weights.detach(), dim=0)
            elif source.weight_method == "sum":
                weights = torch.ones(len(source.inputs_offsets), dtype=torch.float32)
            else:
                raise ValueError(f"Unsupported BiFPN fusion: {source.weight_method}")
        self.register_buffer("normalized_weights", weights.clone())

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        nodes = [
            resample(inputs[offset]) * self.normalized_weights[index]
            for index, (offset, resample) in enumerate(
                zip(self.inputs_offsets, self.resample.values(), strict=True)
            )
        ]
        result = nodes[0]
        for node in nodes[1:]:
            result = result + node
        return result


def _prepare_export_fusions(detector: torch.nn.Module) -> None:
    """Replace only stack-plus-reduction fusion with equivalent Mul/Add."""
    if detector.training:
        raise ValueError("Export fusion requires evaluation mode")
    for name, module in list(detector.named_modules()):
        if isinstance(module, FpnCombine):
            parent_name, _, child_name = name.rpartition(".")
            parent = detector.get_submodule(parent_name)
            setattr(parent, child_name, _ExportFpnCombine(module).eval())


def export_detector(
    name: str,
    input_size: tuple[int, int],
    weights: Path,
    output: Path,
    opset: int,
    customer_contract: dict[str, Any],
) -> None:
    detector = create_model(name, pretrained=False, pretrained_backbone=False)
    # The saved spec is untrusted even when its hash is internally consistent.
    # Bind decoding to the actual pinned exporter, not to spec-derived geometry.
    params = customer_contract["inference"]["params"]
    for declared, actual in (
        ("n_classes", "num_classes"),
        ("min_level", "min_level"),
        ("max_level", "max_level"),
        ("num_scales", "num_scales"),
        ("anchor_scale", "anchor_scale"),
    ):
        if params[declared] != getattr(detector.config, actual):
            raise ValueError(f"EfficientDet exporter differs from declared {declared}")
    ratios = [
        ratio if isinstance(ratio, (int, float)) else list(ratio)
        for ratio in detector.config.aspect_ratios
    ]
    if params["aspect_ratios"] != ratios:
        raise ValueError("EfficientDet exporter differs from declared aspect_ratios")
    output_names = [
        f"{kind}_{level}"
        for kind in ("class", "box")
        for level in range(detector.config.min_level, detector.config.max_level + 1)
    ]
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    detector.load_state_dict(checkpoint, strict=True)
    detector.eval()
    _prepare_export_fusions(detector)
    sample = torch.zeros((1, 3, *input_size), dtype=torch.float32)
    options = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    with torch.inference_mode():
        class_heads, box_heads = detector(sample)
        reference_shapes = [list(head.shape) for head in class_heads + box_heads]
        declared_outputs = customer_contract["outputs"]
        if [value["name"] for value in declared_outputs] != output_names or [
            value["shape"] for value in declared_outputs
        ] != reference_shapes:
            raise ValueError(
                "EfficientDet eager raw heads differ from declared outputs"
            )
        torch.onnx.export(
            detector,
            sample,
            str(output),
            input_names=["images"],
            output_names=output_names,
            opset_version=opset,
            **options,
        )

    graph = onnx.shape_inference.infer_shapes(onnx.load(output))
    # SAME padding leaves symbolic output metadata in the legacy tracer even
    # with a fixed input. Bind it to actual eager head shapes; graph ops stay intact.
    for value, shape in zip(graph.graph.output, reference_shapes, strict=True):
        value.type.tensor_type.shape.ClearField("dim")
        for dimension in shape:
            value.type.tensor_type.shape.dim.add().dim_value = dimension
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    """Use the pinned effdet dependency and verify the declared checkpoint before loading."""
    declared = customer_contract["export"]
    expected = declared["checkpoint_sha256"]
    if CHECKPOINTS.get(customer_contract["model"]) != (
        declared.get("weights"),
        expected,
    ):
        raise ValueError("EfficientDet checkpoint differs from pinned Model identity")
    with tempfile.TemporaryDirectory(
        prefix="effdet-weights-", dir=output.parent
    ) as directory:
        checkpoint = Path(weights)
        if not checkpoint.is_file():
            if weights != customer_contract["export"][
                "weights"
            ] or not weights.startswith("https://"):
                raise ValueError("Unexpected EfficientDet checkpoint URL")
            checkpoint = Path(directory) / "checkpoint.pth"
            urllib.request.urlretrieve(weights, checkpoint)
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(
                "EfficientDet checkpoint SHA-256 differs from its declaration"
            )
        export_detector(
            customer_contract["model"],
            tuple(customer_contract["input"]["shape"][2:]),
            checkpoint,
            output,
            opset,
            customer_contract,
        )
