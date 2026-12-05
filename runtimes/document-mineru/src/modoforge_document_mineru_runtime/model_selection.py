"""Resolve MinerU models and OCR language groups."""

from __future__ import annotations

from collections.abc import Sequence

from langcodes import Language

from modoforge_document_mineru_runtime.errors import InvalidArgumentError
from modoforge_document_mineru_runtime.manifest import PROVIDERS, SUPPORTED_MODELS


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]): model for model in SUPPORTED_MODELS}
    normalized = _normalize_languages(languages)
    if requested_model is not None:
        if requested_model not in by_id:
            raise InvalidArgumentError(
                f"unsupported MinerU model: {requested_model}", reason="model_invalid"
            )
        if normalized and not _supports_languages(
            by_id[requested_model].get("supported_languages", ()), normalized
        ):
            raise InvalidArgumentError(
                f"MinerU model {requested_model} does not support languages: "
                f"{', '.join(languages)}",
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
        f"no MinerU model supports languages: {', '.join(languages)}",
        reason="languages_unsupported",
    )


def resolve_language(languages: Sequence[str]) -> str | None:
    normalized = _normalize_languages(languages)
    if not normalized:
        return None
    supported = SUPPORTED_MODELS[0].get("supported_languages", ())
    if not _supports_languages(supported, normalized):
        raise InvalidArgumentError(
            f"MinerU does not support language hint: {languages[0]}",
            reason="languages_unsupported",
        )
    return _mineru_language(normalized[0])


def _mineru_language(language: str) -> str:
    parsed = Language.get(language)
    primary = parsed.language
    script = parsed.script or parsed.maximize().script
    direct = {
        "zh": "ch", "en": "ch", "ja": "ch", "ko": "korean", "ta": "ta",
        "te": "te", "kn": "ka", "th": "th", "el": "el",
    }
    if primary in direct:
        return direct[primary]
    if primary in {"ar", "fa", "ug", "ur", "ps", "sd", "bal"} or script == "Arab":
        return "arabic"
    if primary in {"ru", "be", "uk"}:
        return "east_slavic"
    if script == "Cyrl":
        return "cyrillic"
    if script == "Deva":
        return "devanagari"
    if script == "Latn":
        return "ch"
    raise InvalidArgumentError(
        f"MinerU does not support language hint: {language}",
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


def _normalize_languages(languages: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(_normalize_language(language) for language in languages)
    if len(normalized) > 1:
        raise InvalidArgumentError(
            "MinerU accepts at most one language hint", reason="languages_invalid"
        )
    return normalized


def _normalize_language(language: str) -> str:
    value = language.strip()
    if not value:
        raise InvalidArgumentError(
            "MinerU language hints must not be empty", reason="languages_invalid"
        )
    return Language.get(value).to_tag()


__all__ = ["resolve_language", "resolve_model"]