"""Device selection for MinerU pipeline execution."""

from __future__ import annotations

import os

from modoforge_document_mineru_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "apple-silicon", "cuda"})


def resolve_device(requested: str | None) -> str:
    device = (requested or "auto").strip().lower()
    if device == "auto":
        return "auto"
    family = device.split(":", 1)[0]
    if family not in SUPPORTED_DEVICES:
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; expected auto, cpu, apple-silicon, cuda, or cuda:N",
            reason="unsupported_device",
        )
    if family == "cuda" and ":" in device:
        index = device.partition(":")[2]
        if not index.isdigit():
            raise InvalidArgumentError(f"invalid CUDA device {requested!r}", reason="unsupported_device")
    return device


def subprocess_environment(device: str) -> dict[str, str]:
    environment = os.environ.copy()
    if device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("cuda:"):
        environment["CUDA_VISIBLE_DEVICES"] = device.partition(":")[2]
    return environment


__all__ = ["SUPPORTED_DEVICES", "resolve_device", "subprocess_environment"]