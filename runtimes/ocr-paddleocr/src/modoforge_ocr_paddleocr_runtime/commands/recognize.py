"""Recognize text in one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_ocr_paddleocr_runtime.commands.inference import run_inference
from modoforge_ocr_paddleocr_runtime.providers import OCR_PROVIDER
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "recognize")


def run(args: argparse.Namespace) -> int:
    RUNTIME.resolve_provider(kind=None, provider=args.provider)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input image does not exist: {input_path}", reason="input_missing"
        )
    payload = run_inference(args, OCR_PROVIDER.recognize, input_path)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.result_json:
        output = Path(args.result_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


__all__ = ["add_arguments", "run"]