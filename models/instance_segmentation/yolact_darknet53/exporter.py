"""Hash-verified YOLACT source preparation and isolated locked CPU exporter."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from package_common import PackageError, sha256_file

REVISION = "902073d414728280b496c5f0a59a8e8285b3c13c"
SOURCE_FILES = {
    "yolact.py": "b8d43734955dbcedddaa781643000d49309a10d7a3113d8333891d879459f8bb",
    "backbone.py": "66e53aa5bd7ad35f978a13f3f5c82728a7c073c463c2a2b22a67f924008ed6a7",
    "data/config.py": "f1386cb5787eb260638f127a8bb6d04843506c527aa85c655574967819238139",
    "layers/interpolate.py": "e502fdd29086933d3a5aa10cfaa19b3063d97609e0aed217771001d9b87251a3",
    "utils/functions.py": "e3adc9e8121c0a20c95539bee00045f541427d883fdbbb8ca05a0d160203c902",
    "utils/timer.py": "082ecd0fdd58a9e66fa7e8e9618e22ed3886ca1ceef286aa9e265d98bf35cfd2",
}

CHECKPOINTS = {
    "yolact_resnet50": {
        "file": "yolact_resnet50_54_800000.pth",
        "url": "https://huggingface.co/dbolya/yolact-resnet50/resolve/main/yolact_resnet50_54_800000.pth?download=true",
        "original_drive_url": "https://drive.google.com/file/d/1yp7ZbbDwvMiFJEq4ptVKTYTI2VeRDXl0/view?usp=sharing",
        "historical_mirror_url": "https://ucdavis365-my.sharepoint.com/:u:/g/personal/yongjaelee_ucdavis_edu/EUVpxoSXaqNIlssoLKOEoCcB1m0RpzGq_Khp5n1VX3zcUw",
        "readme_mask_ap": 28.2,
        "readme_split": "COCO test-dev",
        "hf_revision": "5c7479044b53b9b6372ad1ee6862f264350e3b8b",
        "expected_sha256": "c12bb7a7e0343281db7f1407b376970bb52651f121d0b60bc4a49207acb6d6d7",
        "pinned_url": "https://huggingface.co/dbolya/yolact-resnet50/resolve/5c7479044b53b9b6372ad1ee6862f264350e3b8b/yolact_resnet50_54_800000.pth?download=true",
        "sha256": "c12bb7a7e0343281db7f1407b376970bb52651f121d0b60bc4a49207acb6d6d7",
        "size_bytes": 127300392,
        "drive_error": "HTTP Error 404: Not Found",
    },
    "yolact_darknet53": {
        "file": "yolact_darknet53_54_800000.pth",
        "url": "https://huggingface.co/dbolya/yolact-darknet53/resolve/main/yolact_darknet53_54_800000.pth?download=true",
        "original_drive_url": "https://drive.google.com/file/d/1dukLrTzZQEuhzitGkHaGjphlmRJOjVnP/view?usp=sharing",
        "historical_mirror_url": "https://ucdavis365-my.sharepoint.com/:u:/g/personal/yongjaelee_ucdavis_edu/ERrao26c8llJn25dIyZPhwMBxUp2GdZTKIMUQA3t0djHLw",
        "readme_mask_ap": 28.7,
        "readme_split": "COCO test-dev",
        "hf_revision": "dc689c67d30ed51f0b96310a8a48d2921163d5c6",
        "expected_sha256": "ff3edb54bc2e41b54a95cdd7e9ea748343db3f43d0caf6732cbee856a57aad9b",
        "pinned_url": "https://huggingface.co/dbolya/yolact-darknet53/resolve/dc689c67d30ed51f0b96310a8a48d2921163d5c6/yolact_darknet53_54_800000.pth?download=true",
        "sha256": "ff3edb54bc2e41b54a95cdd7e9ea748343db3f43d0caf6732cbee856a57aad9b",
        "size_bytes": 193707566,
        "drive_error": "HTTP Error 404: Not Found",
    },
    "yolact_base": {
        "file": "yolact_base_54_800000.pth",
        "url": "https://huggingface.co/dbolya/yolact-base/resolve/main/yolact_base_54_800000.pth?download=true",
        "original_drive_url": "https://drive.google.com/file/d/1UYy3dMapbH1BnmtZU4WH1zbYgOzzHHf_/view?usp=sharing",
        "historical_mirror_url": "https://ucdavis365-my.sharepoint.com/:u:/g/personal/yongjaelee_ucdavis_edu/EYRWxBEoKU9DiblrWx2M89MBGFkVVB_drlRd_v5sdT3Hgg",
        "readme_mask_ap": 29.8,
        "readme_split": "COCO test-dev",
        "hf_revision": "14bbd585b1e1b06e65dff660e293c45d04603e59",
        "expected_sha256": "6ffc8a3f4257d800e6a3973b0f8c1e9ba9d50dc336a8ec9fbca305b64ca033d9",
        "pinned_url": "https://huggingface.co/dbolya/yolact-base/resolve/14bbd585b1e1b06e65dff660e293c45d04603e59/yolact_base_54_800000.pth?download=true",
        "sha256": "6ffc8a3f4257d800e6a3973b0f8c1e9ba9d50dc336a8ec9fbca305b64ca033d9",
        "size_bytes": 203536497,
        "drive_error": "HTTP Error 404: Not Found",
    },
    "yolact_im700": {
        "file": "yolact_im700_54_800000.pth",
        "url": "https://huggingface.co/dbolya/yolact-im700/resolve/main/yolact_im700_54_800000.pth?download=true",
        "original_drive_url": "https://drive.google.com/file/d/1lE4Lz5p25teiXV-6HdTiOJSnS7u7GBzg/view?usp=sharing",
        "historical_mirror_url": "https://ucdavis365-my.sharepoint.com/:u:/g/personal/yongjaelee_ucdavis_edu/Eagg5RSc5hFEhp7sPtvLNyoBjhlf2feog7t8OQzHKKphjw",
        "readme_mask_ap": 31.2,
        "readme_split": "COCO test-dev",
        "hf_revision": "63c74edfcd3d0b334552943f7d912d0570d7e075",
        "expected_sha256": "684c4fa3e4b0db6ab416e7fe1c8ad3b2859befd251c525ac55d9f2ce82ee3610",
        "pinned_url": "https://huggingface.co/dbolya/yolact-im700/resolve/63c74edfcd3d0b334552943f7d912d0570d7e075/yolact_im700_54_800000.pth?download=true",
        "sha256": "684c4fa3e4b0db6ab416e7fe1c8ad3b2859befd251c525ac55d9f2ce82ee3610",
        "size_bytes": 201181071,
        "drive_error": "HTTP Error 404: Not Found",
    },
}


def export_onnx(
    customer_contract: dict, *, weights: str, output: Path, opset: int
) -> None:
    model = customer_contract["model"]
    if model not in CHECKPOINTS or opset != 17:
        raise PackageError("YOLACT requires a declared plain checkpoint and opset 17")
    checkpoint = weights
    if checkpoint.startswith("https://"):
        if checkpoint != CHECKPOINTS[model]["pinned_url"]:
            raise PackageError("YOLACT weights URL differs from the pinned checkpoint")
        cache = os.environ.get("YOLACT_CHECKPOINT_CACHE")
        if cache:
            local = Path(cache).expanduser().resolve() / CHECKPOINTS[model]["file"]
            if local.exists():
                if sha256_file(local) != CHECKPOINTS[model]["sha256"]:
                    raise PackageError("YOLACT cached checkpoint SHA256 mismatch")
                checkpoint = str(local)
    else:
        checkpoint = str(Path(checkpoint).expanduser().resolve())
    uv = shutil.which("uv")
    if uv is None:
        raise PackageError("uv is required for the locked isolated YOLACT exporter")
    with tempfile.TemporaryDirectory(prefix="yolact-package-") as directory:
        sandbox = Path(directory)
        repository = sandbox / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "https://github.com/dbolya/yolact.git",
                str(repository),
            ],
            check=True,
        )
        dependency = sandbox / "source"
        dependency.mkdir()
        for name, expected in SOURCE_FILES.items():
            blob = subprocess.check_output(
                ["git", "-C", str(repository), "show", f"{REVISION}:{name}"]
            )
            if hashlib.sha256(blob).hexdigest() != expected:
                raise PackageError(f"Unreviewed YOLACT source dependency {name}")
            if name == "yolact.py":
                blob = blob.replace(
                    b"torch.cuda.current_device()",
                    b"# CPU export: omit import-time CUDA initialization",
                )
                blob = blob.replace(
                    b"use_jit = torch.cuda.device_count() <= 1", b"use_jit = False"
                )
            if name == "yolact.py":
                blob = blob.replace(
                    b"state_dict = torch.load(path)",
                    b"state_dict = torch.load(path, map_location='cpu', weights_only=True)",
                )
            target = dependency / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        (dependency / "data/__init__.py").write_text("from .config import *\n")
        (dependency / "utils/__init__.py").write_text("")
        (dependency / "layers/__init__.py").write_text(
            "class Detect:\n    def __init__(self,*args,**kwargs): pass\n    def __call__(self,predictions,net): return predictions\n"
        )
        for name in ("yolact_source.py", "yolact_source.py.lock"):
            shutil.copyfile(Path(__file__).with_name(name), sandbox / name)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        subprocess.run(
            [
                uv,
                "run",
                "--no-project",
                "--locked",
                "--script",
                str(sandbox / "yolact_source.py"),
                "--source",
                str(dependency),
                "--checkpoint",
                checkpoint,
                "--sha256",
                CHECKPOINTS[model]["sha256"],
                "--model",
                model,
                "--output",
                str(output.resolve()),
            ],
            cwd=sandbox,
            env=env,
            check=True,
        )
