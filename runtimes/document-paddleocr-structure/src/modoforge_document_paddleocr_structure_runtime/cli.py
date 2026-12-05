"""CLI entrypoint for the PP-StructureV3 runtime."""

from __future__ import annotations

import argparse

from modoforge_document_paddleocr_structure_runtime.commands import analyze, doctor, models_pull
from modoforge_document_paddleocr_structure_runtime.device import resolve_device
from modoforge_document_paddleocr_structure_runtime.manifest import model_scan_rules
from modoforge_document_paddleocr_structure_runtime.runtime import (
    RUNTIME,
    configure_runtime_environment,
)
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
    cli.register_model_pull(models_pull)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if hasattr(args, "device"):
        args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
