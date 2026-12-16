# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["torch==2.7.1+cpu", "torchvision==0.22.1+cpu", "onnx==1.16.2", "numpy==1.26.0", "opencv-python-headless==4.10.0.84"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Customer API and isolated pinned-source ULFG export worker.

Upstream license notice (also applies to downloaded source/checkpoints):
MIT License

Copyright (c) 2019 linzai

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

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
import torch

REVISION = "dffdddda9794a50607cba8f318507a28c1c27cab"
REPOSITORY = "https://github.com/linzaer/ultra-light-fast-generic-face-detector-1mb"


def _export_isolated(customer_contract, *, weights, output, opset):
    name = customer_contract["model"]
    args = argparse.Namespace(
        model=name,
        repo=REPOSITORY,
        weights=weights,
        checkpoint_sha256=customer_contract["export"].get("checkpoint_sha256"),
        output=str(output),
        opset=opset,
    )
    if (
        not isinstance(args.checkpoint_sha256, str)
        or len(args.checkpoint_sha256) != 64
        or any(
            character not in "0123456789abcdef" for character in args.checkpoint_sha256
        )
    ):
        raise ValueError("ULFG requires a source-bound checkpoint_sha256")
    _, family, resolution = args.model.split("_")
    width = int(resolution)
    if (
        family not in ("Slim", "RFB")
        or width not in (320, 640)
        or args.repo != REPOSITORY
        or args.opset != 13
    ):
        raise ValueError("Unsupported pinned ULFG source contract")
    filename = f"version-{'slim' if family == 'Slim' else 'RFB'}-{width}.pth"
    expected_url = f"{REPOSITORY}/raw/{REVISION}/models/pretrained/{filename}"
    if customer_contract["export"]["weights"] != expected_url:
        raise ValueError("Unexpected ULFG checkpoint URL")
    checkpoint_bytes = None
    if str(weights) != expected_url:
        local_checkpoint = Path(weights).expanduser().resolve()
        if not local_checkpoint.is_file():
            raise ValueError(
                "ULFG weights must be the canonical URL or a local checkpoint file"
            )
        checkpoint_bytes = local_checkpoint.read_bytes()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != args.checkpoint_sha256:
            raise ValueError("ULFG checkpoint digest mismatch")
    with tempfile.TemporaryDirectory(prefix="ulfg-source-") as work:
        checkout = Path(work) / "upstream"
        subprocess.run(
            ["git", "clone", "--quiet", REPOSITORY, str(checkout)], check=True
        )
        subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--quiet", "--detach", REVISION],
            check=True,
        )
        if checkpoint_bytes is None:
            checkpoint_bytes = (checkout / "models/pretrained" / filename).read_bytes()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != args.checkpoint_sha256:
            raise ValueError("ULFG checkpoint digest mismatch")
        # Both loaders consume the same private snapshot of the verified bytes,
        # not a caller-controlled path that can change after validation.
        checkpoint = Path(work) / "verified-checkpoint.pth"
        checkpoint.write_bytes(checkpoint_bytes)
        # Only the verified pinned source is added; no inherited repo or cwd imports.
        sys.path.insert(0, str(checkout))
        from vision.ssd.config.fd_config import define_img_size

        define_img_size(width)
        from vision.ssd.mb_tiny_fd import create_mb_tiny_fd
        from vision.ssd.mb_tiny_RFB_fd import create_Mb_Tiny_RFB_fd

        create = create_mb_tiny_fd if family == "Slim" else create_Mb_Tiny_RFB_fd
        model = create(2, is_test=False, device=torch.device("cpu"))
        model.load(str(checkpoint))
        model.eval()
        reference = create(2, is_test=True, device=torch.device("cpu"))
        reference.load(str(checkpoint))
        reference.eval()
        torch.manual_seed(0)
        sample = torch.randn(1, 3, width * 3 // 4, width)
        from vision.utils.box_utils import (
            center_form_to_corner_form,
            convert_locations_to_boxes,
        )

        with torch.no_grad():
            logits, locations = model(sample)
            probabilities, boxes = reference(sample)
            torch.testing.assert_close(torch.softmax(logits, 2), probabilities)
            decoded = center_form_to_corner_form(
                convert_locations_to_boxes(locations, reference.priors, 0.1, 0.2)
            )
            torch.testing.assert_close(decoded, boxes)
        torch.onnx.export(
            model,
            sample,
            args.output,
            input_names=["input"],
            output_names=["logits", "locations"],
            opset_version=args.opset,
            dynamo=False,
        )
        graph = onnx.load(args.output)
        onnx.checker.check_model(graph)
        if any(
            node.op_type in {"Softmax", "Exp", "NonMaxSuppression", "Div", "Sub"}
            for node in graph.graph.node
        ):
            raise ValueError(
                "Normalization or postprocessing leaked into raw ULFG ONNX"
            )
        print("ULFG_RAW_UPSTREAM_EQUIVALENCE_PASS", args.model, flush=True)


def export_onnx(customer_contract, *, weights, output, opset):
    import json

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            json.dumps(customer_contract),
            weights,
            str(output),
            str(opset),
        ],
        check=True,
    )


if __name__ == "__main__":
    import json

    _export_isolated(
        json.loads(sys.argv[1]),
        weights=sys.argv[2],
        output=Path(sys.argv[3]),
        opset=int(sys.argv[4]),
    )
