"""Resolve PaddleOCR-VL models while enforcing its language-hint capability."""

from __future__ import annotations

from collections.abc import Sequence

from modoforge_document_paddleocr_vl_runtime.errors import InvalidArgumentError
from modoforge_document_paddleocr_vl_runtime.manifest import PROVIDERS, SUPPORTED_MODELS


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]) for model in SUPPORTED_MODELS}
    if requested_model is not None and requested_model not in by_id:
        raise InvalidArgumentError(
            f"unsupported PaddleOCR-VL model: {requested_model}", reason="model_invalid"
        )
    if languages:
        raise InvalidArgumentError(
            "PaddleOCR-VL does not accept language hints",
            reason="languages_unsupported",
        )
    return requested_model or str(PROVIDERS[0]["default_model"])


__all__ = ["resolve_model"]