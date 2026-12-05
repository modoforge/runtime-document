"""HPD-Parsing runtime health checks."""

from __future__ import annotations

import argparse
import platform

from modoforge_document_paddleocr_hpd_runtime.providers import get_document_analysis_provider
from modoforge_document_paddleocr_hpd_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> int | None:
    print(f"models root: {RUNTIME.models_root}")
    print(f"platform: {platform.system()} {platform.machine()}")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        print("HPD-Parsing requires Linux x86-64 or an NVIDIA Linux container")
        return 1
    return None


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = get_document_analysis_provider("paddleocr-hpd").health_check()
    print(f"provider paddleocr-hpd: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]