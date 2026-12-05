"""Runtime health checks."""

from __future__ import annotations

import argparse

from modoforge_document_paddleocr_vl_runtime.device import deployment_profile
from modoforge_document_paddleocr_vl_runtime.providers import get_document_analysis_provider
from modoforge_document_paddleocr_vl_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> None:
    print(f"models root: {RUNTIME.models_root}")
    print(f"deployment profile: {deployment_profile()}")


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = get_document_analysis_provider("paddleocr-vl").health_check()
    print(f"provider paddleocr-vl: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]