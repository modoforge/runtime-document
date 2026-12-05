"""Runtime health checks."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.media_tools import find_media_tool

from modoforge_ocr_rapidocr_runtime.providers import get_ocr_provider
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> None:
    print(f"models root: {RUNTIME.models_root}")
    for name in ("ffmpeg", "ffprobe"):
        print(f"{name}: {find_media_tool(name) or 'NOT FOUND on PATH'}")


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = get_ocr_provider("rapidocr").health_check()
    print(f"provider rapidocr: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]