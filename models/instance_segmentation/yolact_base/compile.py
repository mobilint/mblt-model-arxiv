#!/usr/bin/env python3
"""Compile the exported ONNX model to an MXQ device artifact with qbcompiler.

Inputs: artifacts/<model>.onnx (from export.py) and the calibration directory (from
prepare_calibration.py). Output: artifacts/<model>.mxq and a <model>.compile.json report
beside it. Prerequisite: a qbcompiler wheel
delivered with this package or supplied with the Mobilint SDK; a CUDA GPU
is used by default (--device cpu is slower). --preflight checks the compiler and the
compile configuration without compiling. Only Aries-rb with all four inference modes
is supported by this validated profile.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import preprocessing
from package_common import (
    COMPILE_CONFIG_FILE,
    PackageError,
    artifact_path,
    calibration_output,
    exit_with_package_error,
    import_optional,
    load_calibration_spec,
    load_contract,
    refuse_calibration_output_overlap,
    refuse_overwrite,
    require_file,
    sha256_file,
    verify_calibration_directory,
)

TARGET_DEVICES = ("aries-rb",)


def parse_args(customer_contract: dict, calibration_spec: dict) -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    argument_parser.add_argument(
        "--onnx",
        type=Path,
        default=artifact_path(customer_contract, "onnx"),
        help="exported ONNX model (default: %(default)s)",
    )
    argument_parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=calibration_output(calibration_spec),
        help="calibration images from prepare_calibration.py (default: %(default)s)",
    )
    argument_parser.add_argument(
        "--output",
        type=Path,
        default=artifact_path(customer_contract, "mxq"),
        help="destination MXQ file (default: %(default)s)",
    )
    argument_parser.add_argument(
        "--mblt-output",
        type=Path,
        default=None,
        help="also write the MBLT intermediate artifact to this path",
    )
    argument_parser.add_argument(
        "--target-device",
        choices=TARGET_DEVICES,
        default=customer_contract["compile"]["target_device"],
        help="NPU target (default: %(default)s, the validated profile)",
    )
    argument_parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="gpu",
        help="where calibration and quantization run (default: %(default)s)",
    )
    argument_parser.add_argument(
        "--inference-scheme",
        choices=("all",),
        default=None,
        help="compile all four validated Aries inference modes (default: all)",
    )
    argument_parser.add_argument(
        "--preflight",
        action="store_true",
        help="check qbcompiler and the compile configuration, then exit without compiling",
    )
    argument_parser.add_argument(
        "--force", action="store_true", help="replace an existing MXQ file"
    )
    return argument_parser.parse_args()


def inference_scheme(target_device: str) -> str:
    if target_device not in TARGET_DEVICES:
        raise PackageError("YOLACT supports only the validated aries-rb target")
    return "all"


def load_compile_config(qbcompiler) -> object:
    require_file(COMPILE_CONFIG_FILE, "unpack the complete package")
    try:
        return qbcompiler.CompileConfig.from_file(str(COMPILE_CONFIG_FILE))
    except Exception as error:
        raise PackageError(
            f"the installed qbcompiler cannot load compile_config.json: {error}. Install the "
            "qbcompiler wheel delivered with this package or your Mobilint SDK"
        ) from error


def validate_yolact_config(raw_config: dict, selected_inference_scheme: str) -> None:
    """Reject incompatible settings during preflight, before parsing or compilation."""
    if raw_config.get("preprocessing", {}).get("apply") is not False:
        raise PackageError("YOLACT requires compiler preprocessing.apply=false")
    try:
        calibration = raw_config["quantization"]["calibration"]
        output_mode = calibration["outputList"][calibration["output"]]
    except (KeyError, IndexError, TypeError) as error:
        raise PackageError(
            "YOLACT output quantization setting is missing or invalid"
        ) from error
    if (
        output_mode != "Ch"
        or raw_config.get("inferenceScheme") != "all"
        or selected_inference_scheme != "all"
    ):
        raise PackageError("YOLACT requires per-channel outputs and all four modes")
    for section, key in [
        ("resourceManagement", "useGPUOnlyForCalibration"),
        ("quantization.calibration", "optimizeLut"),
        ("advancedQuantization.hessianQuant", "accumulationDevice"),
    ]:
        value = raw_config
        for part in section.split("."):
            value = value.get(part, {})
        if key in value:
            raise PackageError(
                f"Public-SDK incompatible compile field: {section}.{key}"
            )


def main() -> None:
    customer_contract = load_contract()
    calibration_spec = load_calibration_spec()
    args = parse_args(customer_contract, calibration_spec)
    default_inference_scheme = inference_scheme(args.target_device)
    selected_inference_scheme = args.inference_scheme or default_inference_scheme
    if not args.preflight:
        onnx = require_file(args.onnx.expanduser().resolve(), "run export.py first")
        calibration_dir = args.calibration_dir.expanduser().absolute()
        if not calibration_dir.is_dir():
            raise PackageError(
                f"{calibration_dir} does not exist; run prepare_calibration.py first"
            )
        samples = verify_calibration_directory(calibration_dir, calibration_spec)
    qbcompiler = import_optional(
        "qbcompiler",
        "install the qbcompiler wheel supplied with your Mobilint SDK (it is not on PyPI)",
    )
    config = load_compile_config(qbcompiler)
    validate_yolact_config(
        json.loads(COMPILE_CONFIG_FILE.read_text()), selected_inference_scheme
    )
    version = getattr(qbcompiler, "__version__", "unknown")
    report = {
        "qbcompiler_version": version,
        "target_device": args.target_device,
        "inference_scheme": selected_inference_scheme,
        "compile_device": args.device,
        "config_version": customer_contract["compile"].get("config_version"),
    }
    if args.preflight:
        report["preflight"] = "ok"
        print(json.dumps(report, indent=2))
        return
    output = args.output.expanduser().resolve()
    report_path = output.with_suffix(".compile.json")
    mblt = (
        args.mblt_output.expanduser().resolve()
        if args.mblt_output is not None
        else None
    )
    # Validate every destination before any directory creation or SDK write.
    for destination in (output, report_path, mblt):
        if destination is not None:
            refuse_calibration_output_overlap(destination, calibration_dir)
    refuse_overwrite(output, args.force)
    output.parent.mkdir(parents=True, exist_ok=True)
    if mblt is not None:
        refuse_overwrite(mblt, args.force)
        mblt.parent.mkdir(parents=True, exist_ok=True)
        qbcompiler.mblt_compile(
            model=str(onnx),
            mblt_save_path=str(mblt),
            target_device=args.target_device,
            backend="onnx",
            device="cpu",
        )
        report["mblt"] = str(mblt)
        report["mblt_sha256"] = sha256_file(mblt)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="yolact-calibration-") as directory:
        snapshot = Path(directory)
        for index, sample in enumerate(samples):
            name = sample["file"]
            image = calibration_dir / name
            if (
                Path(name).name != name
                or image.is_symlink()
                or sha256_file(image) != sample["sha256"]
            ):
                raise PackageError(
                    "YOLACT calibration bytes differ from held-out profile"
                )
            tensor, _geometry = preprocessing.preprocess(image, customer_contract)
            np.save(snapshot / f"{index:04d}.npy", tensor, allow_pickle=False)
        qbcompiler.mxq_compile(
            model=str(onnx),
            calib_data_path=str(snapshot),
            save_path=str(output),
            backend="onnx",
            target_device=args.target_device,
            inference_scheme=selected_inference_scheme,
            compile_config=config,
            device=args.device,
        )
    report["mxq"] = str(output)
    report["mxq_sha256"] = sha256_file(output)
    report["compile_seconds"] = round(time.perf_counter() - started, 1)
    # qbcompiler logs to standard output, so the report is also kept beside the artifact.
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report["report"] = str(report_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    exit_with_package_error(main)
