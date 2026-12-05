"""CLI entrypoint for the HPD-Parsing runtime."""

from __future__ import annotations

import argparse

from modoforge_document_paddleocr_hpd_runtime.commands import analyze, doctor
from modoforge_document_paddleocr_hpd_runtime.device import resolve_device
from modoforge_document_paddleocr_hpd_runtime.manifest import model_scan_rules
from modoforge_document_paddleocr_hpd_runtime.providers import download_model
from modoforge_document_paddleocr_hpd_runtime.runtime import RUNTIME, configure_runtime_environment
from modoforge_runtime_common.runtime_cli import RuntimeCLI


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-document-paddleocr-hpd-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "analyze",
        add_arguments=analyze.add_arguments,
        run=analyze.run,
        help="analyze one document with official HPD-Parsing",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_downloads(download_model)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if args.command == "analyze":
        args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())