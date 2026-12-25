#!/usr/bin/env python3
"""Compile ULFG only for its validated Aries/all profile.

The unchanged preprocessed compiler runtime owns calibration and SDK execution.
This ULFG-only entry point rejects profile-changing CLI overrides before any SDK
import, ONNX lookup, output creation or compiler call (including --preflight).
"""

import ulfg_compile_runtime


def main() -> None:
    customer_contract = ulfg_compile_runtime.load_contract()
    compile_profile = customer_contract.get("compile")
    profile = customer_contract.get("profile")
    if not (
        isinstance(compile_profile, dict)
        and isinstance(profile, dict)
        and compile_profile.get("target_device") == "aries-rb"
        and profile.get("target_device") == "aries-rb"
    ):
        raise ulfg_compile_runtime.PackageError(
            "ULFG compile requires the canonical aries-rb profile; "
            "target/scheme overrides must match the validated profile"
        )
    calibration_spec = ulfg_compile_runtime.load_calibration_spec()
    args = ulfg_compile_runtime.parse_args(customer_contract, calibration_spec)
    target = compile_profile["target_device"]
    selected_scheme = args.inference_scheme or ulfg_compile_runtime.inference_scheme(
        args.target_device
    )
    # The ULFG public projection retains the required profile target. Both profile
    # targets were validated before registering shared parser defaults.
    if (
        not customer_contract["model"].startswith("ULFG_")
        or profile["target_device"] != target
        or target != "aries-rb"
        or args.target_device != target
        or compile_profile.get("inference_scheme", "all") != "all"
        or selected_scheme != "all"
    ):
        raise ulfg_compile_runtime.PackageError(
            "ULFG requires the validated aries-rb target and all inference schemes; "
            "target/scheme overrides must match the validated profile"
        )
    ulfg_compile_runtime.main()


if __name__ == "__main__":
    ulfg_compile_runtime.exit_with_package_error(main)
