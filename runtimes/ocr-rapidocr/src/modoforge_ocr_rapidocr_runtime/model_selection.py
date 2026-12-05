"""Resolve a RapidOCR model from an explicit id or language hints."""

from __future__ import annotations

from collections.abc import Sequence

from langcodes import Language

from modoforge_ocr_rapidocr_runtime.errors import InvalidArgumentError
from modoforge_ocr_rapidocr_runtime.manifest import PROVIDERS, SUPPORTED_MODELS


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]): model for model in SUPPORTED_MODELS}
    if requested_model is not None:
        if requested_model not in by_id:
            raise InvalidArgumentError(
                f"unsupported RapidOCR model: {requested_model}",
                reason="model_invalid",
            )
        if requested_model == "PP-OCRv6-tiny" and any(
            _language_matches(_normalize_language(language), "ja")
            for language in languages
        ):
            raise InvalidArgumentError(
                "RapidOCR PP-OCRv6-tiny does not support languages: ja",
                reason="languages_unsupported",
            )
        return requested_model

    normalized = tuple(_normalize_language(language) for language in languages)
    if len(normalized) != len(set(normalized)):
        raise InvalidArgumentError(
            "RapidOCR languages must be unique", reason="languages_invalid"
        )
    default_model = str(PROVIDERS[0]["default_model"])
    if not normalized:
        return default_model

    for model in SUPPORTED_MODELS:
        supported = model.get("supported_languages", ())
        if all(
            any(_language_matches(language, candidate) for candidate in supported)
            for language in normalized
        ):
            return str(model["id"])
    raise InvalidArgumentError(
        f"no RapidOCR model supports languages: {', '.join(languages)}",
        reason="languages_unsupported",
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
            "RapidOCR language hints must not be empty", reason="languages_invalid"
        )
    return Language.get(value).to_tag()


__all__ = ["resolve_model"]