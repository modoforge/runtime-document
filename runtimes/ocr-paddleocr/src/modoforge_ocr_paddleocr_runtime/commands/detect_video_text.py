"""Detect text in selected video frames without recognizing characters."""

from __future__ import annotations

import argparse

from modoforge_ocr_paddleocr_runtime.commands.recognize_video import run_video
from modoforge_ocr_paddleocr_runtime.providers import OCR_PROVIDER
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "detect-video-text")


def run(args: argparse.Namespace) -> int:
    return run_video(args, OCR_PROVIDER.detect_video_text)


__all__ = ["add_arguments", "run"]
