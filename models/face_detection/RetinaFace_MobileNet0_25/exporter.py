# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["torch==2.7.1+cpu", "torchvision==0.22.1+cpu", "onnx==1.16.2", "numpy==1.26.0"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Export biubug6/Pytorch_Retinaface raw heads from the pinned upstream source.

The contract's ``checkpoint_sha256`` selects the release (Google Drive file, upstream
config); an unknown digest fails before anything is downloaded or loaded. The graph
keeps the three raw heads (box regressions, two-class logits, landmark regressions)
as the Model recorded them. A fixed 1x1 Conv maps the external RGB input
``(pixel - 127) / 128`` exactly to upstream's BGR ``pixel - (104, 117, 123)``.

Upstream license notice (also applies to the downloaded source and checkpoints):
MIT License

Copyright (c) 2019

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPOSITORY = "https://github.com/biubug6/Pytorch_Retinaface"
REVISION = "b984b4b775b2c4dced95c1eadd195a5c7d32a60b"
UPSTREAM_BGR_MEAN = (104.0, 117.0, 123.0)
SIZE = 640
OPSET = 13
_DRIVE_VIEW = "https://drive.google.com/file/d/{}/view"
_DRIVE_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
)
# Checkpoint SHA-256 (the Model's recorded identity) -> (Model, Google Drive file id,
# upstream data.config name, whether the state keys carry DataParallel's "module.").
RELEASES: dict[str, tuple[str, str, str, bool]] = {
    # mobilenet0.25_Final.pth
    "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220": (
        "RetinaFace_MobileNet0_25",
        "15zP8BP-5IvWXWZoYTNdvUJUiBqZ1hxu1",
        "cfg_mnet",
        False,
    ),
    # Resnet50_Final.pth
    "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d": (
        "RetinaFace_ResNet50",
        "14KX6VqF69MdSPk3Tr9PlDYbq7ArpdNUW",
        "cfg_re50",
        True,
    ),
}


def release(checkpoint_sha256: str, model: str) -> tuple[str, str, str, bool]:
    """(view URL, download URL, upstream config, module-prefixed) for a Model's digest."""
    if checkpoint_sha256 not in RELEASES:
        raise ValueError(
            f"No verified RetinaFace release for checkpoint {checkpoint_sha256!r}"
        )
    release_model, file_id, config, prefixed = RELEASES[checkpoint_sha256]
    if release_model != model:
        raise ValueError(
            f"RetinaFace checkpoint {checkpoint_sha256!r} is {release_model}'s release"
        )
    return (
        _DRIVE_VIEW.format(file_id),
        _DRIVE_DOWNLOAD.format(file_id),
        config,
        prefixed,
    )


def _load_upstream_file(path: Path):
    """Execute one file of the verified pinned checkout as a fresh module."""
    spec = importlib.util.spec_from_file_location(f"upstream_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verified_checkpoint(
    weights: str, view_url: str, download_url: str, expected: str, work: Path
) -> Path:
    if weights == view_url:
        data = urllib.request.urlopen(download_url, timeout=300).read()
    else:
        local = Path(weights).expanduser().resolve()
        if not local.is_file():
            raise ValueError(
                "RetinaFace weights must be the release URL or a local checkpoint file"
            )
        data = local.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("RetinaFace checkpoint digest mismatch")
    # The loader reads a private snapshot of the verified bytes, not the caller's path.
    checkpoint = work / "verified-checkpoint.pth"
    checkpoint.write_bytes(data)
    return checkpoint


def _export_isolated(customer_contract, *, weights, output, opset):
    expected = customer_contract["export"].get("checkpoint_sha256")
    view_url, download_url, config_name, prefixed = release(
        str(expected), customer_contract["model"]
    )
    if customer_contract["export"]["weights"] != view_url:
        raise ValueError("RetinaFace contract checkpoint differs from its release")
    if opset != OPSET or customer_contract["input"]["shape"] != [1, 3, SIZE, SIZE]:
        raise ValueError("Unsupported pinned RetinaFace source contract")
    import onnx
    import torch
    from torch import nn

    class ExternalRgbToUpstreamBgr(nn.Conv2d):
        def __init__(self):
            super().__init__(3, 3, kernel_size=1, bias=True)
            weight = torch.zeros(3, 3, 1, 1)
            for bgr_channel, rgb_channel in enumerate((2, 1, 0)):
                weight[bgr_channel, rgb_channel] = 128.0
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.bias = nn.Parameter(
                127.0 - torch.tensor(UPSTREAM_BGR_MEAN), requires_grad=False
            )

    class RawRetinaFace(nn.Module):
        def __init__(self, network: nn.Module):
            super().__init__()
            self.adapter = ExternalRgbToUpstreamBgr()
            self.network = network

        def forward(self, value):
            return self.network(self.adapter(value))

    with tempfile.TemporaryDirectory(prefix="retinaface-source-") as work:
        checkout = Path(work) / "upstream"
        subprocess.run(
            ["git", "clone", "--quiet", REPOSITORY, str(checkout)], check=True
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--quiet", "--detach", REVISION],
            check=True,
        )
        checkpoint = _verified_checkpoint(
            weights, view_url, download_url, expected, Path(work)
        )
        # Only the verified pinned source is added; no inherited repo or cwd imports.
        sys.path.insert(0, str(checkout))
        upstream_config = _load_upstream_file(checkout / "data/config.py")
        RetinaFace = _load_upstream_file(checkout / "models/retinaface.py").RetinaFace

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prefixed:
            state = {key.removeprefix("module."): value for key, value in state.items()}
        config = dict(getattr(upstream_config, config_name), pretrain=False)
        raw = RetinaFace(cfg=config, phase="train")
        raw.load_state_dict(state, strict=True)
        model = RawRetinaFace(raw.eval()).eval()
        reference = RetinaFace(cfg=config, phase="test")
        reference.load_state_dict(state, strict=True)
        reference.eval()
        generator = torch.Generator().manual_seed(0)
        rgb = torch.randint(0, 256, (1, 3, SIZE, SIZE), generator=generator).float()
        mean = torch.tensor(UPSTREAM_BGR_MEAN).view(1, 3, 1, 1)
        sample = (rgb - 127.0) / 128.0
        with torch.no_grad():
            torch.testing.assert_close(
                model.adapter(sample), rgb.flip(1) - mean, rtol=0, atol=0
            )
            locations, logits, landmarks = model(sample)
            expected_outputs = reference(rgb.flip(1) - mean)
            torch.testing.assert_close(locations, expected_outputs[0])
            torch.testing.assert_close(torch.softmax(logits, -1), expected_outputs[1])
            torch.testing.assert_close(landmarks, expected_outputs[2])
        torch.onnx.export(
            model,
            sample,
            str(output),
            input_names=["input"],
            output_names=["locations", "logits", "landmarks"],
            opset_version=opset,
            dynamo=False,
        )
        graph = onnx.load(str(output))
        onnx.checker.check_model(graph)
        if any(
            node.op_type in {"Softmax", "Exp", "NonMaxSuppression", "Div", "Sub"}
            for node in graph.graph.node
        ):
            raise ValueError(
                "Normalization or postprocessing leaked into raw RetinaFace ONNX"
            )
        print(
            "RETINAFACE_RAW_UPSTREAM_EQUIVALENCE_PASS",
            customer_contract["model"],
            flush=True,
        )


def export_onnx(customer_contract, *, weights, output, opset):
    # The pinned upstream adds itself to sys.path; a child keeps it out of the caller.
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            json.dumps(customer_contract),
            str(weights),
            str(output),
            str(opset),
        ],
        check=True,
    )


if __name__ == "__main__":
    _export_isolated(
        json.loads(sys.argv[1]),
        weights=sys.argv[2],
        output=Path(sys.argv[3]),
        opset=int(sys.argv[4]),
    )
