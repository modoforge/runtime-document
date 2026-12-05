"""Runtime health checks."""

from __future__ import annotations

import argparse

from modoforge_document_mineru_runtime.providers import get_document_analysis_provider
from modoforge_document_mineru_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> None:
    print(f"models root: {RUNTIME.models_root}")


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = get_document_analysis_provider("mineru").health_check()
    print(f"provider mineru: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]