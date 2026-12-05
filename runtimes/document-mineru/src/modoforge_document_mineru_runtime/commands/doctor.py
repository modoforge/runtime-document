"""Runtime health checks."""

from __future__ import annotations

import argparse

from modoforge_document_mineru_runtime.device import resolve_device, small_backend, vlm_engine
from modoforge_document_mineru_runtime.host import host_problem
from modoforge_document_mineru_runtime.providers import DOCUMENT_PROVIDER
from modoforge_document_mineru_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError


def check_runtime(_args: argparse.Namespace) -> int | None:
    print(f"models root: {RUNTIME.models_root}")
    print(f"backends: small models={small_backend()}, language model={vlm_engine()}")
    try:
        print(f"device: {resolve_device('auto')}")
    except InvalidArgumentError as exc:
        print(f"device: UNAVAILABLE ({exc})")
    problem = host_problem()
    print(f"host: {'UNSUPPORTED (' + problem + ')' if problem else 'OK'}")
    return 1 if problem else None


def check_provider(_args: argparse.Namespace) -> int | None:
    ok, message = DOCUMENT_PROVIDER.health_check()
    print(f"provider mineru: {'OK' if ok else 'MISSING'} ({message})")
    return None if ok else 1


CHECKS = (check_runtime, check_provider)

__all__ = ["CHECKS"]
