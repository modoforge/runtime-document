"""Device selection for the ONNX Runtime CPU backend."""

from modoforge_ocr_rapidocr_runtime.errors import InvalidArgumentError


SUPPORTED_DEVICES = frozenset({"cpu"})


def resolve_device(requested: str | None) -> str:
    device = (requested or "auto").strip().lower()
    if device == "auto":
        return "cpu"
    if device != "cpu":
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; expected auto or cpu",
            reason="unsupported_device",
        )
    return device


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]