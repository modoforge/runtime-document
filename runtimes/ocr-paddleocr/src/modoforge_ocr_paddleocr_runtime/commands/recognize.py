"""Recognize text in one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_ocr_paddleocr_runtime.errors import InvalidArgumentError
from modoforge_ocr_paddleocr_runtime.model_selection import resolve_model
from modoforge_ocr_paddleocr_runtime.providers import get_ocr_provider
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "recognize")


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input image does not exist: {input_path}", reason="input_missing"
        )
    payload = get_ocr_provider(args.provider).recognize(
        input_path=input_path,
        model=resolve_model(args.model, args.languages),
        device=args.device,
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.result_json:
        output = Path(args.result_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


__all__ = ["add_arguments", "run"]