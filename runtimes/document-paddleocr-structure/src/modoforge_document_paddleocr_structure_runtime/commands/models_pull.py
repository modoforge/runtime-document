"""Download the official PP-StructureV3 model bundle."""

from __future__ import annotations

import argparse

from modoforge_document_paddleocr_structure_runtime.device import resolve_device
from modoforge_document_paddleocr_structure_runtime.errors import InvalidArgumentError
from modoforge_document_paddleocr_structure_runtime.providers import (
    get_document_analysis_provider,
)
from modoforge_document_paddleocr_structure_runtime.runtime import RUNTIME
from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", required=True, help="PP-Structure pipeline version")
    parser.add_argument("--device", default="auto", help="model initialization device")


def run(args: argparse.Namespace) -> int:
    kind, provider = RUNTIME.resolve_provider(kind=args.kind, provider=args.provider)
    if args.model not in RUNTIME.model_ids(kind, provider):
        raise InvalidArgumentError(
            f"unsupported model {args.model!r}", reason="unsupported_model"
        )
    reporter = ModelDownloadReporter(
        runtime=RUNTIME.name,
        action="pull",
        providers=[f"{kind}:{provider}"],
        total=1,
    )
    reporter.header()
    span = reporter.start(index=1, provider=provider, model=args.model)
    get_document_analysis_provider(provider).download_model(
        model=args.model,
        device=resolve_device(args.device),
    )
    reporter.done(span)
    return 0


__all__ = ["add_arguments", "run"]
