# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["torch==2.7.1+cpu", "torchvision==0.22.1+cpu", "onnx==1.16.2", "numpy==1.26.0", "addict==2.4.0", "yapf==0.32.0"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Export Media-Smart/vedadet TinaFace raw heads from the pinned upstream source.

Each stride emits ``concat(cls, iou)`` logits and box deltas, as the Model recorded them;
sigmoid, anchors and NMS stay outside the graph. A fixed 1x1 Conv maps the external RGB
input ``(pixel - 127) / 128`` exactly to upstream's ``img_norm_cfg`` input, RGB
``pixel - (123.675, 116.28, 103.53)`` with std 1. vedadet's four compiled extensions
back ops (DCN, NMS, focal loss) the BN config never calls in forward, so empty modules
stand in for them and nothing is compiled.

Upstream license notice (also applies to the downloaded source and checkpoint):
Copyright 2020-2021 Media-Smart.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

REPOSITORY = "https://github.com/Media-Smart/vedadet"
REVISION = "54731b9abdc3ca5dcbd9c95fb8abc8f76bad6227"
CONFIG = "configs/trainval/tinaface/tinaface_r50_fpn_bn.py"
WEIGHTS = "https://drive.google.com/file/d/1zZ88-H3721F4V9-9NVpHFrbcpACflrHU/view"
DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=1zZ88-H3721F4V9-9NVpHFrbcpACflrHU&export=download&confirm=t"
)
CHECKPOINT_SHA256 = "b59b4c57d6042676b0aa95861da432c1eed4cd77a91e0bd7c597b8387b400fb9"
UPSTREAM_RGB_MEAN = (123.675, 116.28, 103.53)
STRIDES = (4, 8, 16, 32, 64, 128)
SIZE = 640
OPSET = 13
COMPILED_EXTENSIONS = (
    "vedadet.ops.dcn.deform_conv_ext",
    "vedadet.ops.dcn.deform_pool_ext",
    "vedadet.ops.nms.nms_ext",
    "vedadet.ops.sigmoid_focal_loss.sigmoid_focal_loss_ext",
)


def output_names() -> list[str]:
    names = []
    for stride in STRIDES:
        names += [f"cls_iou_s{stride}", f"deltas_s{stride}"]
    return names


def _verified_checkpoint(weights: str, work: Path) -> Path:
    checkpoint = work / "verified-checkpoint.pth"
    if weights == WEIGHTS:
        with (
            urllib.request.urlopen(DOWNLOAD, timeout=300) as response,
            checkpoint.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
    else:
        local = Path(weights).expanduser().resolve()
        if not local.is_file():
            raise ValueError(
                "TinaFace weights must be the release URL or a local checkpoint file"
            )
        # The loader reads a private snapshot of the verified bytes, not the caller's path.
        shutil.copyfile(local, checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("TinaFace checkpoint digest mismatch")
    return checkpoint


def _import_upstream_models(checkout: Path):
    sys.path.insert(0, str(checkout))
    package = types.ModuleType("vedadet")
    package.__path__ = [str(checkout / "vedadet")]
    sys.modules["vedadet"] = package
    for name in COMPILED_EXTENSIONS:
        sys.modules[name] = types.ModuleType(name)
    import vedadet.ops  # noqa: F401
    from vedacore.misc import Config
    from vedadet.models import build_detector

    return Config, build_detector


def _export_isolated(customer_contract, *, weights, output, opset):
    export = customer_contract["export"]
    if (
        export["weights"] != WEIGHTS
        or export.get("checkpoint_sha256") != CHECKPOINT_SHA256
        or opset != OPSET
        or customer_contract["input"]["shape"] != [1, 3, SIZE, SIZE]
        or [entry["name"] for entry in customer_contract["outputs"]] != output_names()
    ):
        raise ValueError("Unsupported pinned TinaFace source contract")
    import onnx
    import torch
    from torch import nn

    class ExternalRgbToUpstreamRgb(nn.Conv2d):
        def __init__(self):
            super().__init__(3, 3, kernel_size=1, bias=True)
            self.weight = nn.Parameter(
                torch.eye(3).mul(128.0).view(3, 3, 1, 1), requires_grad=False
            )
            self.bias = nn.Parameter(
                127.0 - torch.tensor(UPSTREAM_RGB_MEAN), requires_grad=False
            )

    class RawTinaFace(nn.Module):
        def __init__(self, detector: nn.Module):
            super().__init__()
            self.adapter = ExternalRgbToUpstreamRgb()
            self.detector = detector

        def forward(self, value):
            cls_scores, bbox_preds, iou_preds = self.detector.forward_impl(
                self.adapter(value)
            )
            outputs = []
            for cls_score, bbox_pred, iou_pred in zip(
                cls_scores, bbox_preds, iou_preds, strict=True
            ):
                outputs += [torch.cat((cls_score, iou_pred), dim=1), bbox_pred]
            return tuple(outputs)

    with tempfile.TemporaryDirectory(prefix="tinaface-source-") as work:
        checkout = Path(work) / "upstream"
        subprocess.run(
            ["git", "clone", "--quiet", REPOSITORY, str(checkout)],
            check=True,
            timeout=600,
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--quiet", "--detach", REVISION],
            check=True,
            timeout=120,
        )
        checkpoint = _verified_checkpoint(weights, Path(work))
        config_class, build_detector = _import_upstream_models(checkout)
        config = config_class.fromfile(str(checkout / CONFIG))
        if list(config.strides) != list(STRIDES) or config.num_anchors != 3:
            raise ValueError("Upstream TinaFace config differs from the pinned layout")
        detector = build_detector(config.model)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        detector.load_state_dict(state, strict=True)
        model = RawTinaFace(detector.eval()).eval()
        generator = torch.Generator().manual_seed(0)
        rgb = torch.randint(0, 256, (1, 3, SIZE, SIZE), generator=generator).float()
        mean = torch.tensor(UPSTREAM_RGB_MEAN).view(1, 3, 1, 1)
        sample = (rgb - 127.0) / 128.0
        with torch.no_grad():
            torch.testing.assert_close(
                model.adapter(sample), rgb - mean, rtol=0, atol=2e-5
            )
            outputs = model(sample)
            cls_scores, bbox_preds, iou_preds = detector.forward_impl(rgb - mean)
            for level, stride in enumerate(STRIDES):
                side = SIZE // stride
                cls_iou, deltas = outputs[2 * level], outputs[2 * level + 1]
                if cls_iou.shape != (1, 6, side, side) or deltas.shape != (
                    1,
                    12,
                    side,
                    side,
                ):
                    raise ValueError(f"Unexpected stride {stride} head shapes")
                torch.testing.assert_close(cls_iou[:, :3], cls_scores[level])
                torch.testing.assert_close(cls_iou[:, 3:], iou_preds[level])
                torch.testing.assert_close(deltas, bbox_preds[level])
        torch.onnx.export(
            model,
            sample,
            str(output),
            input_names=["input"],
            output_names=output_names(),
            opset_version=opset,
            dynamo=False,
        )
        graph = onnx.load(str(output))
        onnx.checker.check_model(graph)
        leaked = {
            node.op_type
            for node in graph.graph.node
            if node.op_type
            in {"Sigmoid", "Exp", "NonMaxSuppression", "TopK", "Div", "Sub"}
        }
        if leaked:
            raise ValueError(f"Postprocessing leaked into raw TinaFace ONNX: {leaked}")
        print(
            "TINAFACE_RAW_UPSTREAM_EQUIVALENCE_PASS",
            customer_contract["model"],
            flush=True,
        )


def export_onnx(customer_contract, *, weights, output, opset):
    # The pinned upstream adds itself to sys.path and stubs modules; a child keeps that
    # out of the caller.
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
