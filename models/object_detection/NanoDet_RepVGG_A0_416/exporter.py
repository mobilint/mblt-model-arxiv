"""Export NanoDet raw GFL heads from the pinned upstream inference modules.

The checkpoint is a Lightning checkpoint of RangiLyu/nanodet. Its ``checkpoint_sha256``
selects the release URL and the architecture; an unknown digest fails before anything is
downloaded or loaded. Only reviewed upstream module files, each verified by SHA-256, are
fetched; the network is rebuilt from them and every head is exported raw (class logits
then box distributions, no sigmoid or decode), as the Model recorded it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any

UPSTREAM = "RangiLyu/nanodet"
SOURCE_REVISION = "be9b4a9001d7f9b6fc89c2df31ae8d428e35b4f0"
SOURCE_FILES = {
    "backbone/custom_csp.py": "489886912bf8e50f307d12913d9c6183923aa85fb4a43249047abb0ba431771b",
    "backbone/efficientnet_lite.py": "d10ad9ed7362c98471d61f43932f6bfb18dfc1c2ddc2a25d422cc5eeeed41c56",
    "backbone/ghostnet.py": "d3af66948fd68e1d17b04097096172c456566b592e51d10ae53045a5057ecfd4",
    "backbone/repvgg.py": "1c79f10bedb79fe60a027d350c474e497ad9cfe60e59ce8674f31329dab3d271",
    "backbone/shufflenetv2.py": "18bd365969bdbe63a33e21c327417dd942ef6e8caab7c9439490dbc299061c2c",
    "fpn/fpn.py": "edf8f4729ee4dbc29e5a0a9a2872006cff7104af43ec45120b6dc7e5911a6205",
    "fpn/ghost_pan.py": "1e38ba226e7c32e89c6133cff5855412786352373db9a86f4f7213706c714b35",
    "fpn/pan.py": "fd39c37c8ea720b8fd3833ddc4c82622a4c774def55904916d920901ef927827",
    "fpn/tan.py": "1af61e729c426170ab1f174aaeed65e8cd27cd3bf969ba78a1f487958f941fdb",
    "module/activation.py": "c9000d9fbd03a03b2986a71d74cf761c9bcae5d9a4050cb8063fa207040e3f95",
    "module/conv.py": "3aff5a8742360b5f864b418782be361780f7c893780226f19538a325375265e6",
    "module/init_weights.py": "4d7bb049ad60f1a751952cc0f232d10833721c921f9fd85850b79143d523cf1a",
    "module/norm.py": "7306c3af984554390a21e2ea28fd03726a6862e6f9bfae39abbabe1952e6aa90",
    "module/transformer.py": "dc3a598605f48db1a59358a3e9dd58ea9fd8f305ec096bb101af953f34cd7cdb",
}

# Checkpoint SHA-256 (the Model's recorded identity) -> (release URL, architecture,
# backbone width, square input size, Plus head).
RELEASES: dict[str, tuple[str, str, str, int, bool]] = {
    # NanoDet_m_320
    "08a0bf0dad3648714c91960db4d699242d09ad27bf9492dd13ee754f79c892e9": (
        "https://drive.usercontent.google.com/download?id=1ZkYucuLusJrCb_i63Lid0kYyyLvEiGN3&export=download&confirm=t",
        "shuffle",
        "1.0x",
        320,
        False,
    ),
    # NanoDet_m_416
    "1dc2b6381647c9d3bed6fe2db74bdae3e183e41a389e4ef5b9a2b3c5ed89b9d0": (
        "https://drive.usercontent.google.com/download?id=1jY-Um2VDDEhuVhluP9lE70rG83eXQYhV&export=download&confirm=t",
        "shuffle",
        "1.0x",
        416,
        False,
    ),
    # NanoDet_m_0_5x_320
    "5871b4f2aa49ec55ad3cb08d35ec9c4c2bb41655bd3903d3f4892a9758548bf3": (
        "https://drive.usercontent.google.com/download?id=1rMHkD30jacjRpslmQja5jls86xd0YssR&export=download&confirm=t",
        "shuffle",
        "0.5x",
        320,
        False,
    ),
    # NanoDet_m_1_5x_320
    "d81567ea634e2214de5df543b2f8260d8a058b73719d979856b17ea00d557d11": (
        "https://drive.usercontent.google.com/download?id=1_n1cAWy622LV8wbUnXImtcvcUVPOhYrW&export=download&confirm=t",
        "shuffle",
        "1.5x",
        320,
        False,
    ),
    # NanoDet_m_1_5x_416
    "e0d6763568a8f0552e0114185af7e48f65442d4957094d528cc6eddf2c4b68d4": (
        "https://drive.usercontent.google.com/download?id=1CCYgwX3LWfN7hukcomhEhGWN-qcC3Tv4&export=download&confirm=t",
        "shuffle",
        "1.5x",
        416,
        False,
    ),
    # NanoDet_t_320
    "bde2b3ce83dfd26eb9fa222c80c89f37f4783f917c672e3a335958bee67a828c": (
        "https://drive.usercontent.google.com/download?id=1TqRGZeOKVCb98ehTaE0gJEuND6jxwaqN&export=download&confirm=t",
        "tan",
        "1.0x",
        320,
        False,
    ),
    # NanoDet_Plus_m_320
    "f4c6080f3ef35a64c3030d559438b436462f227ce29700bca71327203e42dea2": (
        "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m_320_checkpoint.ckpt",
        "shuffle",
        "1.0x",
        320,
        True,
    ),
    # NanoDet_Plus_m_416
    "dbfdf81f05e90f7d84f6171cf82b87f68cec0a2532543fd0d9da5b448169c385": (
        "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m_416_checkpoint.ckpt",
        "shuffle",
        "1.0x",
        416,
        True,
    ),
    # NanoDet_Plus_m_1_5x_320
    "c52fa86f0b9be6e0922b61d29547a698cd94fb317e60310ac1c252d37c5ba45e": (
        "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m-1.5x_320_checkpoint.ckpt",
        "shuffle",
        "1.5x",
        320,
        True,
    ),
    # NanoDet_Plus_m_1_5x_416
    "98ee1275414c4628db0a0b1905c18a7f28c778cbf16e966ee4a4d68bffd9eef7": (
        "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-m-1.5x_416_checkpoint.ckpt",
        "shuffle",
        "1.5x",
        416,
        True,
    ),
    # NanoDet_g_416
    "7c8aca0c14ea6c9f6288674252c1d1e94da145f81646b300dc536555ed12a45a": (
        "https://drive.usercontent.google.com/download?id=1f2lH7Ae1AY04g20zTZY7JS_dKKP37hvE&export=download&confirm=t",
        "csp",
        "1.0x",
        416,
        False,
    ),
    # NanoDet_EfficientNet_Lite0_320
    "33773ac17ac31998c668aa5aeba1231b5b4a60825601d3fc882e4d75270ef775": (
        "https://drive.usercontent.google.com/download?id=1Dj1nBFc78GHDI9Wn8b3X4MTiIV2el8qP&export=download&confirm=t",
        "lite0",
        "1.0x",
        320,
        False,
    ),
    # NanoDet_EfficientNet_Lite1_416
    "d63e5b8acd26480da0bef0832ab0ae8a3f1e6eeffadfbfdf0a78335471f2e286": (
        "https://drive.usercontent.google.com/download?id=1ernkb_XhnKMPdCBBtUEdwxIIBF6UVnXq&export=download&confirm=t",
        "lite1",
        "1.0x",
        416,
        False,
    ),
    # NanoDet_EfficientNet_Lite2_512
    "174c6b3b1a607fc42225241280a81beecb51d7ffa60ea206a352be2fbe822ecf": (
        "https://drive.usercontent.google.com/download?id=11V20AxXe6bTHyw3aMkgsZVzLOB31seoc&export=download&confirm=t",
        "lite2",
        "1.0x",
        512,
        False,
    ),
    # NanoDet_RepVGG_A0_416
    "b1dfef630a4f085f68636c596d2355965fc35d5df33a13f7a397f2226143aa77": (
        "https://drive.usercontent.google.com/download?id=1nWZZ1qXb1HuIXwPSYpEyFHHqX05GaFer&export=download&confirm=t",
        "repvgg",
        "1.0x",
        416,
        False,
    ),
}


def _release(checkpoint_sha256: str) -> tuple[str, str, str, int, bool]:
    try:
        return RELEASES[checkpoint_sha256]
    except KeyError as error:
        raise ValueError(
            f"No verified NanoDet release checkpoint with SHA-256 {checkpoint_sha256!r}"
        ) from error


def _download(url: str, destination: Path, expected: str) -> None:
    """Publish only complete bytes with the expected SHA-256."""
    temporary = destination.with_name(f".{destination.name}.download")
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 differs from the pinned file: {url}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_checkpoint(expected: str, weights: str, directory: Path) -> Path:
    """A verified checkpoint: the local --weights file, or a complete download."""
    release_url = _release(expected)[0]
    if weights != release_url:
        local = Path(weights).expanduser().resolve()
        if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Checkpoint SHA-256 differs from the declared release: {local}"
            )
        return local
    checkpoint = directory / "checkpoint.ckpt"
    _download(release_url, checkpoint, expected)
    return checkpoint


def _prepare_source(destination: Path) -> None:
    """Write the reviewed upstream modules as the ``nanodet_source`` package."""
    package = destination / "nanodet_source"
    for directory in ("", "backbone", "fpn", "module"):
        (package / directory).mkdir(parents=True, exist_ok=True)
        (package / directory / "__init__.py").write_text("", encoding="utf-8")
    for name, expected in SOURCE_FILES.items():
        target = package / name
        _download(
            f"https://raw.githubusercontent.com/{UPSTREAM}/{SOURCE_REVISION}/nanodet/model/{name}",
            target,
            expected,
        )
        # Only these reviewed absolute imports are rewritten, after verification.
        if name in {"backbone/repvgg.py", "module/transformer.py"}:
            target.write_bytes(
                target.read_bytes().replace(
                    b"from nanodet.model.module.", b"from nanodet_source.module."
                )
            )


def export_onnx(
    customer_contract: dict[str, Any], *, weights: str, output: Path, opset: int
) -> None:
    from package_common import PackageError

    expected = customer_contract["export"]["checkpoint_sha256"]
    release_url, _, _, size, plus = _release(expected)
    if customer_contract["export"]["weights"] != release_url:
        raise PackageError(
            "NanoDet contract checkpoint differs from its release identity"
        )
    strides = [8, 16, 32, 64] if plus else [8, 16, 32]
    if (
        customer_contract["input"]["shape"] != [1, 3, size, size]
        or customer_contract["input"]["dynamic_axes"]
        or len(customer_contract["outputs"]) != len(strides)
    ):
        raise PackageError(
            "NanoDet exports one static square input and one raw head per stride"
        )
    with tempfile.TemporaryDirectory(prefix="nanodet-export-") as scratch:
        sandbox = Path(scratch)
        checkpoint = _prepare_checkpoint(expected, weights, sandbox)
        _prepare_source(sandbox)
        # The child's working directory holds ``nanodet_source``; the interpreter is clean.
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
            cwd=sandbox,
            check=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"},
        )


# Pinned upstream config facts; the isolated worker cannot import Models helpers.
# reg_max, neck width, backbone channels, head depth, activation, standard Conv.
ARCHITECTURES = {
    "shuffle": (7, 96, (116, 232, 464), 2, "LeakyReLU", False),
    "tan": (7, 128, (116, 232, 464), 2, "LeakyReLU", False),
    "csp": (10, 128, (128, 256, 512), 1, "LeakyReLU", True),
    "lite0": (7, 96, (40, 112, 320), 2, "ReLU6", False),
    "lite1": (10, 128, (40, 112, 320), 3, "ReLU6", False),
    "lite2": (10, 128, (48, 120, 352), 4, "ReLU6", False),
    "repvgg": (10, 128, (96, 192, 512), 2, "ReLU", True),
}
SHUFFLE_WIDTHS = {
    "0.5x": (96, (48, 96, 192)),
    "1.0x": (96, (116, 232, 464)),
    "1.5x": (128, (176, 352, 704)),
}


def architecture_contract(architecture: str, width: str):
    reg_max, channels, backbone, depth, activation, standard = ARCHITECTURES[
        architecture
    ]
    if architecture == "shuffle":
        channels, backbone = SHUFFLE_WIDTHS[width]
    return reg_max, channels, backbone, depth, activation, standard


class CheckpointMetadata:
    """Inert replacement for a Lightning callback used only as a metadata key."""


def build_raw_detector(
    plus: bool, width: str, architecture: str = "shuffle", deploy: bool = False
):
    from nanodet_source.backbone.shufflenetv2 import ShuffleNetV2
    from nanodet_source.fpn.ghost_pan import GhostPAN
    from nanodet_source.fpn.pan import PAN
    from nanodet_source.module.conv import ConvModule, DepthwiseConvModule
    from torch import nn

    reg_max, channels, backbone, depth, activation, standard = architecture_contract(
        architecture, width
    )
    backbone_channels = list(backbone)
    levels = 4 if plus else 3
    kernel = 5 if plus else 3
    convolution = ConvModule if standard else DepthwiseConvModule

    class RawHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_convs = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            convolution(
                                channels,
                                channels,
                                kernel,
                                stride=1,
                                padding=kernel // 2,
                                norm_cfg={"type": "BN"},
                                bias=False,
                                activation=activation,
                            )
                            for _ in range(depth)
                        ]
                    )
                    for _ in range(levels)
                ]
            )
            self.gfl_cls = nn.ModuleList(
                [nn.Conv2d(channels, 80 + 4 * (reg_max + 1), 1) for _ in range(levels)]
            )

        def forward(self, features):
            outputs = []
            for value, convolutions, projection in zip(
                features, self.cls_convs, self.gfl_cls, strict=True
            ):
                for convolution in convolutions:
                    value = convolution(value)
                outputs.append(projection(value))
            return tuple(outputs)

    class RawDetector(nn.Module):
        def __init__(self):
            super().__init__()
            if architecture == "csp":
                from nanodet_source.backbone.custom_csp import CustomCspNet

                self.backbone = CustomCspNet(
                    [
                        ["Conv", 3, 32, 3, 2],
                        ["MaxPool", 3, 2],
                        ["CspBlock", 32, 1, 3, 1],
                        ["CspBlock", 64, 2, 3, 2],
                        ["CspBlock", 128, 2, 3, 2],
                        ["CspBlock", 256, 3, 3, 2],
                    ],
                    out_stages=[3, 4, 5],
                    activation=activation,
                )
            elif architecture.startswith("lite"):
                from nanodet_source.backbone.efficientnet_lite import EfficientNetLite

                self.backbone = EfficientNetLite(
                    "efficientnet_" + architecture,
                    activation=activation,
                    pretrain=False,
                )
            elif architecture == "repvgg":
                from nanodet_source.backbone.repvgg import RepVGG

                self.backbone = RepVGG(
                    "A0",
                    out_stages=(2, 3, 4),
                    activation=activation,
                    last_channel=512,
                    deploy=deploy,
                )
            else:
                self.backbone = ShuffleNetV2(
                    model_size=width if architecture == "shuffle" else "1.0x",
                    out_stages=(2, 3, 4),
                    activation=activation,
                    pretrain=False,
                )
            if architecture == "tan":
                from nanodet_source.fpn.tan import TAN

                self.fpn = TAN(
                    backbone_channels,
                    channels,
                    [20, 20],
                    8,
                    1,
                    4,
                    0.1,
                    activation="LeakyReLU",
                )
            elif plus:
                self.fpn = GhostPAN(
                    backbone_channels,
                    channels,
                    use_depthwise=True,
                    kernel_size=5,
                    num_extra_level=1,
                    activation="LeakyReLU",
                )
            else:
                self.fpn = PAN(backbone_channels, channels, num_outs=3)
            self.head = RawHead()

        def forward(self, image):
            return self.head(self.fpn(self.backbone(image)))

    return RawDetector().cpu().eval()


def fuse_repvgg_detector(model, width: str):
    """Fuse verified training branches and strict-load every deploy tensor."""
    import torch

    deployed = build_raw_detector(False, width, "repvgg", deploy=True)
    source = model.state_dict()
    fused = {}
    for name, module in model.backbone.named_modules():
        if hasattr(module, "repvgg_convert"):
            kernel, bias = module.repvgg_convert()
            prefix = "backbone." + name + ".rbr_reparam."
            fused[prefix + "weight"] = torch.from_numpy(kernel)
            fused[prefix + "bias"] = torch.from_numpy(bias)
    for key in deployed.state_dict():
        if key not in fused:
            fused[key] = source[key]
    deployed.load_state_dict(fused, strict=True)
    return deployed


def enable_static_attention(model) -> None:
    """Equivalent self-attention without torch 2.7's opset-13-only unflatten.

    Only the pinned TAN's sequence-first, unmasked eval self-attention is
    supported. Parameters, attention Softmax and surrounding LayerNorm stay
    inside the exported network; the caller proves native/compatibility parity.
    """
    import types

    import torch
    from torch import nn
    from torch.nn import functional

    def static_self_attention(self, query, key, value):
        if query is not key or query is not value or self.training:
            raise ValueError(
                "Static TAN attention requires unmasked eval self-attention"
            )
        if (
            self.batch_first
            or self.bias_k is not None
            or self.bias_v is not None
            or self.add_zero_attn
        ):
            raise ValueError("Unsupported TAN attention contract")
        length, batch, dimension = query.shape
        width = self.embed_dim // self.num_heads
        q, k, v = functional.linear(
            query, self.in_proj_weight, self.in_proj_bias
        ).chunk(3, dim=-1)
        q = q.reshape(length, batch * self.num_heads, width).transpose(0, 1)
        k = k.reshape(length, batch * self.num_heads, width).transpose(0, 1)
        v = v.reshape(length, batch * self.num_heads, width).transpose(0, 1)
        weights = torch.softmax(torch.bmm(q * (width**-0.5), k.transpose(1, 2)), dim=-1)
        attended = (
            torch.bmm(weights, v).transpose(0, 1).reshape(length, batch, dimension)
        )
        output = functional.linear(attended, self.out_proj.weight, self.out_proj.bias)
        return output, weights.reshape(batch, self.num_heads, length, length).mean(
            dim=1
        )

    count = 0
    for module in model.modules():
        if isinstance(module, nn.MultiheadAttention):
            module.forward = types.MethodType(static_self_attention, module)
            count += 1
    if count != 1:
        raise ValueError("Pinned TAN requires exactly one MultiheadAttention")


def validate_raw_graph(graph, architecture: str) -> None:
    """Only TAN's internal attention Softmax belongs in the raw network."""
    attention = []
    for node in graph.graph.node:
        if node.op_type in {"Sigmoid", "NonMaxSuppression"}:
            raise ValueError(
                "Raw NanoDet graph unexpectedly contains decode operations"
            )
        if node.op_type == "Softmax":
            if (
                architecture != "tan"
                or "/fpn/transformer/encoders/" not in node.name
                or "/attn/" not in node.name
            ):
                raise ValueError(
                    "Raw NanoDet graph unexpectedly contains non-attention Softmax"
                )
            attention.append(node)
    if architecture == "tan" and len(attention) != 1:
        raise ValueError("TAN must retain its single attention Softmax")


def load_detector_weights(model, path: Path, digest: str, plus: bool) -> None:
    import torch

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("NanoDet checkpoint SHA256 mismatch")
    # Never import Lightning or run checkpoint callbacks. The only historical
    # custom global is replaced by a method-free, local metadata holder.
    with torch.serialization.safe_globals(
        [
            (
                CheckpointMetadata,
                "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
            )
        ]
    ):
        checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    prefix = "avg_model." if plus else "model."
    selected = {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not selected or any(
        not isinstance(value, torch.Tensor) for value in selected.values()
    ):
        raise ValueError("Expected an inference tensor state dictionary")
    expected = set(model.state_dict())
    ignored = set(selected) - expected
    # DFL projection is moved to predict; aux branches and unused legacy
    # regression layers are not dependencies of the inference forward graph.
    allowed = ("aux_fpn.", "aux_head.") if plus else ("head.gfl_reg.",)
    invalid = {
        key
        for key in ignored
        if key != "head.distribution_project.project" and not key.startswith(allowed)
    }
    if invalid:
        raise ValueError(f"Unexpected NanoDet state keys: {sorted(invalid)}")
    model.load_state_dict(
        {key: value for key, value in selected.items() if key in expected}, strict=True
    )


def measure_parity(reference, actual, *, kind: str, probe: str) -> dict:
    """Assert parity and retain reproducible error statistics per raw head."""
    import numpy as np

    measurements = []
    for before, after in zip(reference, actual, strict=True):
        before, after = np.asarray(before), np.asarray(after)
        np.testing.assert_allclose(after, before, rtol=1e-3, atol=2e-4)
        error = np.abs(after.astype(np.float64) - before.astype(np.float64))
        relative = error / np.maximum(np.abs(before), np.finfo(np.float32).tiny)
        measurements.append(
            {
                "shape": list(before.shape),
                "max_abs_error": float(error.max()),
                "max_rel_error": float(relative.max()),
            }
        )
    return {
        "kind": kind,
        "probe": probe,
        "rtol": 1e-3,
        "atol": 2e-4,
        "relative_denominator_floor": float(np.finfo(np.float32).tiny),
        "heads": measurements,
    }


def _export_checkpoint(payload: dict[str, Any]) -> None:
    """Rebuild, load, verify and export the raw detector (runs in the source sandbox)."""
    import numpy as np
    import onnx
    import onnxruntime
    import torch

    customer_contract = payload["contract"]
    expected = customer_contract["export"]["checkpoint_sha256"]
    _, architecture, width, size, plus = _release(expected)
    output = Path(payload["output"])
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = build_raw_detector(plus, width, architecture)
    load_detector_weights(model, Path(payload["checkpoint"]), expected, plus)
    tensor = torch.randn(1, 3, size, size)
    if architecture == "tan":
        with torch.no_grad():
            probes = (tensor, torch.zeros_like(tensor))
            native = [model(probe) for probe in probes]
            enable_static_attention(model)
            for probe, reference_heads in zip(probes, native, strict=True):
                measure_parity(
                    [head.numpy() for head in reference_heads],
                    [head.numpy() for head in model(probe)],
                    kind="tan-native-static",
                    probe="tan",
                )
    if architecture == "repvgg":
        deployed = fuse_repvgg_detector(model, width)
        with torch.no_grad():
            for probe in (tensor, torch.zeros_like(tensor)):
                measure_parity(
                    [head.numpy() for head in model(probe)],
                    [head.numpy() for head in deployed(probe)],
                    kind="repvgg-training-deploy",
                    probe="repvgg",
                )
        model = deployed
    input_name = customer_contract["input"]["name"]
    with torch.no_grad():
        reference = model(tensor)
        torch.onnx.export(
            model,
            tensor,
            str(output),
            input_names=[input_name],
            output_names=[item["name"] for item in customer_contract["outputs"]],
            opset_version=payload["opset"],
            dynamo=False,
        )
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    validate_raw_graph(graph, architecture)
    session_options = onnxruntime.SessionOptions()
    session_options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(
        str(output), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {input_name: tensor.numpy()})
    raw_channels = 80 + 4 * (architecture_contract(architecture, width)[0] + 1)
    for item, observed in zip(customer_contract["outputs"], actual, strict=True):
        if (
            list(np.shape(observed)) != item["shape"]
            or item["shape"][1] != raw_channels
        ):
            raise ValueError(f"Unexpected raw head shape: {np.shape(observed)}")
    measure_parity(
        [head.numpy() for head in reference],
        actual,
        kind="torch-onnxruntime",
        probe="seed-0-random",
    )
