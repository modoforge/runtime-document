"""CUDA device selection for HPD-Parsing."""

from __future__ import annotations

from modoforge_document_paddleocr_hpd_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cuda"})


def resolve_device(requested: str | None) -> str:
    device = (requested or "auto").strip().lower()
    if device == "auto":
        device = "cuda"
    if device.split(":", 1)[0] != "cuda":
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; HPD-Parsing requires CUDA",
            reason="unsupported_device",
        )
    if device != "cuda":
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; HPD-Parsing accepts auto or cuda",
            reason="unsupported_device",
        )
    if not _cuda_available():
        raise InvalidArgumentError(
            f"requested device {device!r} is not available",
            reason="device_unavailable",
        )
    return device


def _cuda_available() -> bool:
    try:
        import torch
    except (ImportError, OSError):
        return False
    return bool(torch.cuda.is_available())


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]