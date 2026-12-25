#!/usr/bin/env python3
"""Profile-bound runtime arguments for ULFG customer inference and evaluation."""

from typing import Any

import ulfg_inference_runtime
from package_common import PackageError, exit_with_package_error
from ulfg_inference_runtime import MxqRunner, OnnxRunner, open_runner

shared_runtime_arguments = ulfg_inference_runtime.add_runtime_arguments

__all__ = ["MxqRunner", "OnnxRunner", "add_runtime_arguments", "main", "open_runner"]


def add_runtime_arguments(argument_parser: Any, customer_contract: dict) -> None:
    """Retain shared runtime flags but bind ULFG to its validated target."""
    compile_profile = customer_contract.get("compile")
    profile = customer_contract.get("profile")
    if not (
        isinstance(compile_profile, dict)
        and isinstance(profile, dict)
        and compile_profile.get("target_device") == "aries-rb"
        and profile.get("target_device") == "aries-rb"
    ):
        raise PackageError("ULFG runtime requires the canonical aries-rb profile")

    class ProfileArgumentParser:
        def add_argument(self, *args: Any, **kwargs: Any) -> Any:
            if args == ("--target-device",):
                kwargs["choices"] = (customer_contract["compile"]["target_device"],)
            return argument_parser.add_argument(*args, **kwargs)

    shared_runtime_arguments(ProfileArgumentParser(), customer_contract)


def main() -> None:
    """Apply profile-bound argument parsing to the shared inference entry point."""
    ulfg_inference_runtime.add_runtime_arguments = add_runtime_arguments
    ulfg_inference_runtime.main()


if __name__ == "__main__":
    exit_with_package_error(main)
