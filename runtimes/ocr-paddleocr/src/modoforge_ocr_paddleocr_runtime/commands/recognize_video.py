"""Recognize text in selected video frames without image intermediates."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modoforge_ocr_paddleocr_runtime.commands.inference import run_inference
from modoforge_ocr_paddleocr_runtime.providers import OCR_PROVIDER
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_protocol.ocr import VideoOCRRequestError, normalize_video_ocr_request


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "recognize-video")


def run(args: argparse.Namespace) -> int:
    return run_video(args, OCR_PROVIDER.recognize_video)


def run_video(args: argparse.Namespace, method: Callable[..., dict[str, Any]]) -> int:
    RUNTIME.resolve_provider(kind=None, provider=args.provider)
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
    payload = run_inference(args, method, input_path, **_read_request())
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


def _read_request() -> dict[str, Any]:
    try:
        payload = json.loads(sys.stdin.read())
    except json.JSONDecodeError as exc:
        raise InvalidArgumentError(
            f"video OCR request is invalid JSON: {exc}", reason="request_invalid"
        ) from exc
    try:
        return normalize_video_ocr_request(payload)
    except VideoOCRRequestError as exc:
        raise InvalidArgumentError(str(exc), reason=exc.reason) from exc


__all__ = ["add_arguments", "run"]
