"""CLI entrypoint for the RapidOCR runtime."""

from __future__ import annotations

import argparse

from modoforge_ocr_rapidocr_runtime.commands import (
    detect_video_text,
    doctor,
    recognize,
    recognize_video,
)
from modoforge_ocr_rapidocr_runtime.device import resolve_device
from modoforge_ocr_rapidocr_runtime.manifest import model_scan_rules
from modoforge_ocr_rapidocr_runtime.providers import download_model
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME, configure_runtime_environment
from modoforge_runtime_common.runtime_cli import RuntimeCLI


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-ocr-rapidocr-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "recognize",
        add_arguments=recognize.add_arguments,
        run=recognize.run,
        help="recognize text in one image",
    )
    cli.register_command(
        "recognize-video",
        add_arguments=recognize_video.add_arguments,
        run=recognize_video.run,
        help="recognize text in selected video frames",
    )
    cli.register_command(
        "detect-video-text",
        add_arguments=detect_video_text.add_arguments,
        run=detect_video_text.run,
        help="detect text in selected video frames without recognition",
    )
    cli.register_doctor(doctor.CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_model_downloads(download_model)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if hasattr(args, "device"):
        args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())