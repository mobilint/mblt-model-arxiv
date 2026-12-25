#!/usr/bin/env python3
"""Compile the exported ONNX model to an MXQ device artifact with qbcompiler.

Inputs: artifacts/<model>.onnx (from export.py) and the calibration directory (from
prepare_calibration.py). Each calibration image is first transformed by
preprocessing.calibration_image (the geometry the compiler pipeline does not apply) and
written losslessly to a temporary directory the compiler calibrates on. Output: artifacts/<model>.mxq and a <model>.compile.json report
beside it. Prerequisite: a qbcompiler wheel
delivered with this package or supplied with the Mobilint SDK; a CUDA GPU
is used by default (--device cpu is slower). --preflight checks the compiler and the
compile configuration without compiling.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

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

TARGET_DEVICES = ("aries-rb", "regulus-ra", "regulus-rb")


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
        choices=("single", "all"),
        default=None,
        help="plans to compile: single for single-core inference, all for all supported "
        "plans (default: all on Aries, single on Regulus)",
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
    return "single" if target_device.startswith("regulus") else "all"


def load_compile_config(qbcompiler) -> object:
    require_file(COMPILE_CONFIG_FILE, "unpack the complete package")
    try:
        return qbcompiler.CompileConfig.from_file(str(COMPILE_CONFIG_FILE))
    except Exception as error:
        raise PackageError(
            f"the installed qbcompiler cannot load compile_config.json: {error}. Install the "
            "qbcompiler wheel delivered with this package or your Mobilint SDK"
        ) from error


def main() -> None:
    customer_contract = load_contract()
    calibration_spec = load_calibration_spec()
    args = parse_args(customer_contract, calibration_spec)
    qbcompiler = import_optional(
        "qbcompiler",
        "install the qbcompiler wheel supplied with your Mobilint SDK (it is not on PyPI)",
    )
    if not args.preflight:
        require_file(args.onnx.expanduser().resolve(), "run export.py first")
    selected_inference_scheme = args.inference_scheme or inference_scheme(
        args.target_device
    )
    config = load_compile_config(qbcompiler)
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
    onnx = require_file(args.onnx.expanduser().resolve(), "run export.py first")
    calibration_dir = args.calibration_dir.expanduser().absolute()
    if not calibration_dir.is_dir():
        raise PackageError(
            f"{calibration_dir} does not exist; run prepare_calibration.py first"
        )
    verified_samples = verify_calibration_directory(calibration_dir, calibration_spec)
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
    pil = import_optional("PIL.Image", "install the packages in requirements.txt").Image
    with tempfile.TemporaryDirectory(
        prefix="calibration-images-", dir=output.parent
    ) as temporary:
        transformed = Path(temporary)
        calibration_records = []
        for index, sample in enumerate(verified_samples):
            image = calibration_dir / sample["file"]
            destination = transformed / f"{index:04d}.png"
            pil.fromarray(
                preprocessing.calibration_image(image, customer_contract)
            ).save(destination)
            calibration_records.append(
                {
                    "source": sample["source"],
                    "source_sha256": sample["sha256"],
                    "image_sha256": sha256_file(destination),
                }
            )
        qbcompiler.mxq_compile(
            model=str(onnx),
            calib_data_path=str(transformed),
            save_path=str(output),
            backend="onnx",
            target_device=args.target_device,
            inference_scheme=selected_inference_scheme,
            compile_config=config,
            device=args.device,
        )
    report["calibration"] = calibration_records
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
