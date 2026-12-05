"""Resolve a PP-StructureV3 text model from an explicit id or language hints."""

from __future__ import annotations

from collections.abc import Sequence

from langcodes import Language

from modoforge_document_paddleocr_structure_runtime.manifest import PROVIDERS, SUPPORTED_MODELS
from modoforge_runtime_common.errors import InvalidArgumentError


def resolve_model(requested_model: str | None, languages: Sequence[str]) -> str:
    by_id = {str(model["id"]): model for model in SUPPORTED_MODELS}
    normalized = tuple(_normalize_language(language) for language in languages)
    if len(normalized) != len(set(normalized)):
        raise InvalidArgumentError(
            "PP-StructureV3 languages must be unique", reason="languages_invalid"
        )
    if requested_model is not None:
        if requested_model not in by_id:
            raise InvalidArgumentError(
                f"unsupported PP-StructureV3 model: {requested_model}", reason="model_invalid"
            )
        if not _supports_languages(by_id[requested_model]["supported_languages"], normalized):
            raise InvalidArgumentError(
                f"{requested_model} does not support languages: {', '.join(languages)}",
                reason="languages_unsupported",
            )
        return requested_model
    default_model = str(PROVIDERS[0]["default_model"])
    compatible = tuple(
        str(model["id"])
        for model in SUPPORTED_MODELS
        if _supports_languages(model["supported_languages"], normalized)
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
    if model not in {str(item["id"]) for item in SUPPORTED_MODELS}:
        raise InvalidArgumentError(
            f"unsupported PP-StructureV3 model: {model}", reason="model_invalid"
        )
    return f"{model}_det", f"{model}_rec"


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
            "PP-StructureV3 language hints must not be empty", reason="languages_invalid"
        )
    return Language.get(value).to_tag()


__all__ = ["resolve_model", "resolve_ocr_model_names"]
