"""Resolve a PaddleOCR model from an explicit id or language hints."""

from __future__ import annotations

from collections.abc import Sequence

from langcodes import Language

from modoforge_ocr_paddleocr_runtime.manifest import PROVIDERS, SUPPORTED_MODELS
from modoforge_runtime_common.errors import InvalidArgumentError


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]): model for model in SUPPORTED_MODELS}
    normalized = tuple(_normalize_language(language) for language in languages)
    if len(normalized) != len(set(normalized)):
        raise InvalidArgumentError(
            "PaddleOCR languages must be unique", reason="languages_invalid"
        )
    if requested_model is not None:
        if requested_model not in by_id:
            raise InvalidArgumentError(
                f"unsupported PaddleOCR model: {requested_model}", reason="model_invalid"
            )
        if not _supports_languages(by_id[requested_model]["supported_languages"], normalized):
            raise InvalidArgumentError(
                f"{requested_model} does not support languages: {', '.join(languages)}",
                reason="languages_unsupported",
            )
        return requested_model
    default_model = str(PROVIDERS[0]["default_model"])
    if not normalized:
        return default_model

    compatible = tuple(
        str(model["id"])
        for model in SUPPORTED_MODELS
        if _supports_languages(model.get("supported_languages", ()), normalized)
    )
    if default_model in compatible:
        return default_model
    if compatible:
        return compatible[0]
    raise InvalidArgumentError(
        f"no PaddleOCR model supports languages: {', '.join(languages)}",
        reason="languages_unsupported",
    )


def _supports_languages(supported: Sequence[str], requested: Sequence[str]) -> bool:
    return all(
        any(_language_matches(language, candidate) for candidate in supported)
        for language in requested
    )


def _language_matches(requested: str, supported: str) -> bool:
    requested_language = Language.get(requested)
    supported_language = Language.get(supported)
    if requested_language.language != supported_language.language:
        return False
    if supported_language.script is None:
        return True
    return requested_language.maximize().script == supported_language.maximize().script


def _normalize_language(language: str) -> str:
    value = language.strip()
    if not value:
        raise InvalidArgumentError(
            "PaddleOCR language hints must not be empty", reason="languages_invalid"
        )
    return Language.get(value).to_tag()


__all__ = ["resolve_model"]