"""Analyze one document with PP-StructureV3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_document_paddleocr_structure_runtime.errors import InvalidArgumentError
from modoforge_document_paddleocr_structure_runtime.model_selection import resolve_model
from modoforge_document_paddleocr_structure_runtime.providers import (
    get_document_analysis_provider,
)
from modoforge_document_paddleocr_structure_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "analyze")


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input document does not exist: {input_path}", reason="input_missing"
        )
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = get_document_analysis_provider(args.provider).analyze(
        input_path=input_path,
        output_dir=output_dir,
        model=resolve_model(args.model, args.languages),
        device=args.device,
        languages=tuple(args.languages),
        caps=args.caps,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


__all__ = ["add_arguments", "run"]
