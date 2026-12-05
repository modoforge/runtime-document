"""CLI entrypoint for the PP-StructureV3 runtime."""

from __future__ import annotations

import argparse
import ctypes
import platform
import sys

from modoforge_document_paddleocr_structure_runtime.commands import analyze, doctor
from modoforge_document_paddleocr_structure_runtime.device import resolve_device
from modoforge_document_paddleocr_structure_runtime.manifest import model_scan_rules
from modoforge_document_paddleocr_structure_runtime.providers import download_model
from modoforge_document_paddleocr_structure_runtime.runtime import (
    RUNTIME,
    configure_runtime_environment,
)
from modoforge_runtime_common.errors import MissingDependencyError
from modoforge_runtime_common.runtime_cli import RuntimeCLI


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-document-paddleocr-structure-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "analyze",
        add_arguments=analyze.add_arguments,
        run=analyze.run,
        help="analyze one document with PP-StructureV3",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_downloads(download_model)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    downloads = args.command == "models" and args.models_command in {"pull", "prefetch"}
    if (hasattr(args, "device") or args.command == "doctor" or downloads) and (
        sys.platform == "linux" and platform.machine() == "aarch64"
    ):
        # Resolve GEMM against system OpenBLAS before importing the ARM Paddle wheel.
        try:
            ctypes.CDLL("libopenblas.so.0", mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise MissingDependencyError(
                "Linux ARM64 requires system OpenBLAS (Debian/Ubuntu: libopenblas0-pthread)",
                reason="openblas_missing",
            ) from exc
    if hasattr(args, "device"):
        args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
