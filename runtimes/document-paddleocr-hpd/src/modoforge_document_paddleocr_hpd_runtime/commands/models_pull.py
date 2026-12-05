"""Download the latest official HPD-Parsing model repository."""

from __future__ import annotations

import argparse

from modoforge_document_paddleocr_hpd_runtime.errors import InvalidArgumentError
from modoforge_document_paddleocr_hpd_runtime.providers import get_document_analysis_provider
from modoforge_document_paddleocr_hpd_runtime.runtime import RUNTIME
from modoforge_runtime_common.manifest_command import add_provider_identity_arguments
from modoforge_runtime_common.model_download_output import ModelDownloadReporter


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_provider_identity_arguments(parser, RUNTIME)
    parser.add_argument("--model", required=True, help="official HPD-Parsing model")
    parser.add_argument("--device", default="cuda", help="download target device profile")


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
        model=args.model, device=args.device
    )
    reporter.done(span)
    return 0


__all__ = ["add_arguments", "run"]