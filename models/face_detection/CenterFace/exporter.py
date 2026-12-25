"""Pin Star-Clouds/CenterFace's published ONNX to a static input with raw heads.

Upstream publishes only an ONNX file (no PyTorch source or checkpoint). Its placeholder
``10x3x32x32`` input is replaced by a static ``1x3xHxW`` input in the external RGB
contract ``(pixel - 127) / 128``; a fixed 1x1 Conv maps it exactly to upstream's raw RGB
pixels, and scale and offset are concatenated into one 4-channel box head. The result is
checked against upstream's own OpenCV DNN inference, as the Model recorded it.

Upstream license notice (also applies to the downloaded ONNX file):
MIT License

Copyright (c) 2019 StarClouds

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
import tempfile
import urllib.request
from pathlib import Path

WEIGHTS = (
    "https://github.com/Star-Clouds/CenterFace/raw/"
    "b82ec0c4844e89fd5a0305986aed9bdf33c72585/models/onnx/centerface.onnx"
)
CHECKPOINT_SHA256 = "77e394b51108381b4c4f7b4baf1c64ca9f4aba73e5e803b2636419578913b5fe"
OPSET = 9
UPSTREAM_OUTPUTS = ("537", "538", "539", "540")


def _verified_source(weights: str, work: Path) -> Path:
    if weights == WEIGHTS:
        with urllib.request.urlopen(WEIGHTS, timeout=120) as response:
            data = response.read()
    else:
        local = Path(weights).expanduser().resolve()
        if not local.is_file():
            raise ValueError(
                "CenterFace weights must be the release URL or a local ONNX file"
            )
        data = local.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("CenterFace ONNX digest mismatch")
    source = work / "centerface.onnx"
    source.write_bytes(data)
    return source


def static_input_graph(onnx, source: Path, height: int, width: int):
    import numpy as np
    from onnx import numpy_helper, shape_inference
    from onnx.helper import make_node, make_tensor_value_info

    model = onnx.load(str(source))
    graph = model.graph
    if [entry.version for entry in model.opset_import] != [OPSET]:
        raise ValueError("Unexpected CenterFace opset")
    if tuple(output.name for output in graph.output) != UPSTREAM_OUTPUTS:
        raise ValueError("Unexpected CenterFace outputs")
    initializers = {tensor.name for tensor in graph.initializer}
    images = [value for value in graph.input if value.name not in initializers]
    if len(images) != 1:
        raise ValueError("CenterFace must have one image input")
    consumed = {name for node in graph.node for name in node.input}
    kept = [tensor for tensor in graph.initializer if tensor.name in consumed]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    adapter_weight = np.zeros((3, 3, 1, 1), dtype=np.float32)
    adapter_weight[range(3), range(3)] = 128.0
    graph.initializer.extend(
        [
            numpy_helper.from_array(adapter_weight, "input_adapter.weight"),
            numpy_helper.from_array(
                np.full(3, 127.0, dtype=np.float32), "input_adapter.bias"
            ),
        ]
    )
    del graph.input[:]
    graph.input.append(
        make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, height, width])
    )
    graph.node.insert(
        0,
        make_node(
            "Conv",
            ["input", "input_adapter.weight", "input_adapter.bias"],
            [images[0].name],
            kernel_shape=[1, 1],
            name="input_adapter",
        ),
    )
    renamed = dict(
        zip(UPSTREAM_OUTPUTS, ("heatmap", "scale", "offset", "landmark"), strict=True)
    )
    for node in graph.node:
        for index, name in enumerate(node.output):
            node.output[index] = renamed.get(name, name)
    graph.node.append(
        make_node("Concat", ["scale", "offset"], ["box"], axis=1, name="box")
    )
    del graph.value_info[:]
    del graph.output[:]
    graph.output.extend(
        make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        for name in ("heatmap", "box", "landmark")
    )
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def check_upstream_equivalence(source: Path, output: Path, height: int, width: int):
    """Upstream prj-python/centerface.py runs the file through OpenCV DNN on raw RGB."""
    import cv2
    import numpy as np
    import onnxruntime

    bgr = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    network = cv2.dnn.readNetFromONNX(str(source))
    network.setInput(
        cv2.dnn.blobFromImage(
            bgr, 1.0, (width, height), (0, 0, 0), swapRB=True, crop=False
        )
    )
    heatmap, scale, offset, landmark = network.forward(list(UPSTREAM_OUTPUTS))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    sample = ((rgb - 127.0) / 128.0).transpose(2, 0, 1)[None]
    session = onnxruntime.InferenceSession(
        str(output), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {"input": sample})
    expected = (heatmap, np.concatenate((scale, offset), axis=1), landmark)
    for name, got, want in zip(
        ("heatmap", "box", "landmark"), actual, expected, strict=True
    ):
        if got.shape != want.shape or (height // 4, width // 4) != got.shape[2:]:
            raise ValueError(f"CenterFace {name} shape {got.shape} != {want.shape}")
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4, err_msg=name)


def export_onnx(customer_contract, *, weights, output, opset):
    from package_common import PackageError, import_optional

    onnx = import_optional("onnx", "install the packages in requirements.txt")
    export = customer_contract["export"]
    shape = customer_contract["input"]["shape"]
    if (
        export["weights"] != WEIGHTS
        or export.get("checkpoint_sha256") != CHECKPOINT_SHA256
        or opset != OPSET
        or len(shape) != 4
        or shape[:2] != [1, 3]
        or shape[2] % 4
        or shape[3] % 4
    ):
        raise PackageError("Unsupported pinned CenterFace source contract")
    height, width = shape[2:]
    with tempfile.TemporaryDirectory(prefix="centerface-source-") as work:
        source = _verified_source(str(weights), Path(work))
        onnx.save(static_input_graph(onnx, source, height, width), str(output))
        check_upstream_equivalence(source, Path(output), height, width)
    print(
        "CENTERFACE_STATIC_INPUT_UPSTREAM_EQUIVALENCE_PASS",
        customer_contract["model"],
        flush=True,
    )
