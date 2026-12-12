"""Runtime health checks."""

from __future__ import annotations

import argparse

from modoforge_ocr_rapidocr_runtime.providers import OCR_PROVIDER
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> int | None:
    print(f"models root: {RUNTIME.models_root}")
    try:
        import av
    except (ImportError, OSError) as exc:
        print(f"PyAV: MISSING ({type(exc).__name__}: {exc})")
        return 1
    print(f"PyAV: OK (av={av.__version__})")
    return None


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = OCR_PROVIDER.health_check()
    print(f"provider rapidocr: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]
