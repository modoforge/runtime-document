"""Device selection for PaddleOCR-VL deployment profiles."""

from __future__ import annotations

import platform

from modoforge_document_paddleocr_vl_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu", "gpu"})


def resolve_device(requested: str | None) -> str:
    device = (requested or "auto").strip().lower()
    if device == "auto":
        return "gpu:0" if _cuda_available() else "cpu"
    family = device.split(":", 1)[0]
    if family not in SUPPORTED_DEVICES:
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; expected auto, cpu, gpu, or gpu:N",
            reason="unsupported_device",
        )
    if family == "gpu" and not _cuda_available():
        raise InvalidArgumentError(
            f"requested device {device!r} is not available",
            reason="device_unavailable",
        )
    return device


def deployment_profile() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "apple-silicon"
    return "cuda" if _cuda_available() else "cpu"


def _cuda_available() -> bool:
    try:
        import paddle
    except (ImportError, OSError):
        return False
    return bool(paddle.device.is_compiled_with_cuda())


__all__ = ["SUPPORTED_DEVICES", "deployment_profile", "resolve_device"]