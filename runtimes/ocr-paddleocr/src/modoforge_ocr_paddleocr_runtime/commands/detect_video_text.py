"""Detect text in selected video frames without recognizing characters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_ocr_paddleocr_runtime.commands.recognize_video import _read_request
from modoforge_ocr_paddleocr_runtime.errors import InvalidArgumentError
from modoforge_ocr_paddleocr_runtime.model_selection import resolve_model
from modoforge_ocr_paddleocr_runtime.providers import get_ocr_provider
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "detect-video-text")


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input video does not exist: {input_path}", reason="input_missing"
        )
    if args.source_stream_index < 0:
        raise InvalidArgumentError(
            "source stream index must be non-negative",
            reason="source_stream_index_invalid",
        )
    request = _read_request()
    payload = get_ocr_provider(args.provider).detect_video_text(
        input_path=input_path,
        source_stream_index=args.source_stream_index,
        time_base=request["time_base"],
        targets=request["targets"],
        regions=request["regions"],
        force_detection=request["force_detection"],
        model=resolve_model(args.model, ()),
        device=args.device,
    )
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


__all__ = ["add_arguments", "run"]