# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["torch==2.7.1+cpu", "torchvision==0.22.1+cpu", "onnx==1.16.2", "numpy==1.26.0", "opencv-python-headless==4.11.0.86", "pillow==12.0.0"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Isolated source environment: export loc, class probabilities, coefficients, prototypes."""

import os
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I", __file__, *sys.argv[1:]])

import argparse
import hashlib
import inspect
import urllib.request
from pathlib import Path

import onnx
import torch


class RawHeads(torch.nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        result = self.detector(images)
        return tuple(result[name] for name in ("loc", "conf", "mask", "proto"))


def export_heads(
    source: Path, checkpoint: str, expected: str, model: str, output: Path
):
    local = Path(checkpoint)
    if checkpoint.startswith("https://"):
        local = source.parent / "checkpoint.pth"
        urllib.request.urlretrieve(checkpoint, local)
    if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
        raise ValueError("YOLACT checkpoint SHA256 mismatch")
    sys.path.insert(0, str(source))
    from data.config import cfg, set_cfg

    set_cfg(model + "_config")
    from yolact import Yolact

    detector = Yolact()
    detector.load_weights(str(local))
    detector.eval()
    wrapper = RawHeads(detector).eval()
    sample = torch.zeros(1, 3, cfg.max_size, cfg.max_size)
    options = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    with torch.no_grad():
        reference = wrapper(sample)
        torch.onnx.export(
            wrapper,
            sample,
            str(output),
            opset_version=17,
            input_names=["images"],
            output_names=["loc", "conf", "mask", "proto"],
            **options,
        )
    graph = onnx.load(output)
    for value, tensor in zip(graph.graph.output, reference, strict=True):
        value.type.tensor_type.shape.ClearField("dim")
        for dimension in tensor.shape:
            value.type.tensor_type.shape.dim.add().dim_value = int(dimension)
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--source", type=Path, required=True)
    argument_parser.add_argument("--checkpoint", required=True)
    argument_parser.add_argument("--sha256", required=True)
    argument_parser.add_argument("--model", required=True)
    argument_parser.add_argument("--output", type=Path, required=True)
    args = argument_parser.parse_args()
    export_heads(args.source, args.checkpoint, args.sha256, args.model, args.output)
