"""Resolve PP-StructureV3 models and compatible OCR language groups."""

from __future__ import annotations

from collections.abc import Sequence

from langcodes import Language

from modoforge_document_paddleocr_structure_runtime.errors import InvalidArgumentError
from modoforge_document_paddleocr_structure_runtime.manifest import PROVIDERS, SUPPORTED_MODELS


LATIN_LANGUAGES = {
    "af", "az", "bs", "cs", "cy", "da", "de", "es", "et", "fr", "ga",
    "hr", "hu", "id", "is", "it", "ku", "la", "lt", "lv", "mi", "ms",
    "mt", "nl", "no", "oc", "pi", "pl", "pt", "ro", "sk", "sl", "sq",
    "sv", "sw", "tl", "tr", "uz", "vi",
}
CYRILLIC_LANGUAGES = {
    "sr", "bg", "mn", "abq", "ady", "kbd", "av", "dar", "inh", "ce",
    "lbe", "lez", "tab",
}
DEVANAGARI_LANGUAGES = {
    "hi", "mr", "ne", "bh", "mai", "ang", "bho", "mah", "sck", "new",
    "gom", "sa", "bgc",
}
ARABIC_LANGUAGES = {"ar", "fa", "ug", "ur"}


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]): model for model in SUPPORTED_MODELS}
    if requested_model is not None:
        if requested_model not in by_id:
            raise InvalidArgumentError(
                f"unsupported PP-StructureV3 model: {requested_model}",
                reason="model_invalid",
            )
        normalized = _normalize_languages(languages)
        if normalized and not _supports_languages(
            by_id[requested_model].get("supported_languages", ()), normalized
        ):
            raise InvalidArgumentError(
                f"PP-StructureV3 model {requested_model} does not support languages: "
                f"{', '.join(languages)}",
                reason="languages_unsupported",
            )
        return requested_model

    normalized = _normalize_languages(languages)
    default_model = str(PROVIDERS[0]["default_model"])
    if not normalized:
        return default_model

    _resolve_language(normalized)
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
        f"no PP-StructureV3 model supports languages: {', '.join(languages)}",
        reason="languages_unsupported",
    )


def resolve_ocr_model_names(model: str) -> tuple[str, str]:
    supported_ids = {str(item["id"]) for item in SUPPORTED_MODELS}
    if model not in supported_ids:
        raise InvalidArgumentError(
            f"unsupported PP-StructureV3 model: {model}",
            reason="model_invalid",
        )
    return f"{model}_det", f"{model}_rec"


def resolve_language(languages: Sequence[str]) -> str | None:
    normalized = _normalize_languages(languages)
    return _resolve_language(normalized) if normalized else None


def _resolve_language(languages: Sequence[str]) -> str:
    selections = tuple(_language_selection(language) for language in languages)
    groups = {group for _key, group in selections}
    if len(groups) != 1:
        raise InvalidArgumentError(
            f"no single PP-StructureV3 OCR model supports languages: {', '.join(languages)}",
            reason="languages_unsupported",
        )
    return selections[0][0]


def _language_selection(language: str) -> tuple[str, str]:
    parsed = Language.get(language)
    primary = parsed.language
    script = parsed.script or parsed.maximize().script
    if primary == "zh":
        key = "chinese_cht" if script == "Hant" else "ch"
        return key, "ppocrv5-server"
    if primary == "en":
        return "en", "ppocrv5-server"
    if primary == "ja":
        return "japan", "ppocrv5-server"
    if primary == "ko":
        return "korean", "ppocrv5-korean"
    if primary in LATIN_LANGUAGES and not (primary in {"az", "ku", "uz"} and script != "Latn"):
        return primary, "ppocrv5-latin"
    if primary in {"ru", "be", "uk"}:
        return primary, "ppocrv5-east-slavic"
    if primary == "sr":
        if script == "Latn":
            return "rs_latin", "ppocrv5-latin"
        return "rs_cyrillic", "ppocrv3-cyrillic"
    if primary in CYRILLIC_LANGUAGES:
        return {"av": "ava", "ce": "che"}.get(primary, primary), "ppocrv3-cyrillic"
    if primary in ARABIC_LANGUAGES:
        return primary, "ppocrv3-arabic"
    if primary in DEVANAGARI_LANGUAGES:
        return primary, "ppocrv3-devanagari"
    if primary == "kn":
        return "ka", "ppocrv3-kannada"
    if primary in {"ta", "te", "th", "el"}:
        return primary, f"ppocr-{primary}"
    raise InvalidArgumentError(
        f"PP-StructureV3 does not support language hint: {language}",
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
    if len(normalized) != len(set(normalized)):
        raise InvalidArgumentError(
            "PP-StructureV3 languages must be unique", reason="languages_invalid"
        )
    return normalized


def _normalize_language(language: str) -> str:
    value = language.strip()
    if not value:
        raise InvalidArgumentError(
            "PP-StructureV3 language hints must not be empty",
            reason="languages_invalid",
        )
    return Language.get(value).to_tag()


__all__ = ["resolve_language", "resolve_model", "resolve_ocr_model_names"]