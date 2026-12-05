"""Static MinerU provider metadata."""

from __future__ import annotations

import json
from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "mineru"
DEFAULT_CAPABILITIES = {
    "multipage": {"default": True, "overridable": False},
    "layout": {"default": True, "overridable": False},
    "reading_order": {"default": True, "overridable": False},
    "tables": {"default": True, "overridable": True},
    "formulas": {"default": True, "overridable": True},
    "figures": {"default": True, "overridable": False},
    "charts": {"default": True, "overridable": False},
    "seals": {"default": True, "overridable": False},
    "native_text_layer": {"default": True, "overridable": False},
    "markdown": {"default": True, "overridable": False},
    "html": {"default": True, "overridable": False},
}
LATIN_LANGUAGES = (
    "af", "az-Latn", "bs", "ca", "cs", "cy", "da", "de", "es", "et", "eu",
    "fi", "fr", "ga", "gl", "hr", "hu", "id", "is", "it", "ku-Latn", "la",
    "lb", "lt", "lv", "mi", "ms", "mt", "nl", "no", "oc", "pl", "pt", "qu",
    "rm", "ro", "sr-Latn", "sk", "sl", "sq", "sv", "sw", "tl", "tr", "uz-Latn",
    "vi",
)
ARABIC_LANGUAGES = ("ar", "fa", "ug", "ur", "ps", "ku-Arab", "sd-Arab", "bal-Arab")
CYRILLIC_LANGUAGES = (
    "ru", "sr-Cyrl", "be", "bg", "uk", "mn", "abq", "ady", "kbd", "av",
    "dar", "inh", "ce", "lbe", "lez", "tab",
)
DEVANAGARI_LANGUAGES = (
    "hi", "mr", "ne", "bh", "mai", "ang", "bho", "mah", "sck", "new", "gom",
    "sa", "bgc",
)
SUPPORTED_LANGUAGES = (
    "zh-Hans", "zh-Hant", "en", "ja", "ko", "ta", "te", "kn", "th", "el",
    *LATIN_LANGUAGES,
    *ARABIC_LANGUAGES,
    *CYRILLIC_LANGUAGES,
    *DEVANAGARI_LANGUAGES,
)
SUPPORTED_MODELS = (
    {
        "id": "pipeline",
        "status": "stable",
        "source": "opendatalab/MinerU",
        "source_type": "mineru_builtin",
        "license": "MinerU Open Source License",
        "model_family": "mineru-pipeline",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "figures", "markdown", "html",
        ],
        "recommended_for": ["structured_documents", "scientific_documents", "scanned_documents"],
        "supported_languages": SUPPORTED_LANGUAGES,
    },
    {
        "id": "vlm",
        "status": "stable",
        "source": "opendatalab/MinerU2.5-Pro-2605-1.2B",
        "source_type": "mineru_builtin",
        "license": "MinerU Open Source License",
        "model_family": "mineru-vlm",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "figures", "charts",
            "markdown", "html",
        ],
        "recommended_for": ["complex_documents", "visual_documents"],
        "supported_languages": SUPPORTED_LANGUAGES,
    },
)

PROVIDERS = (
    {
        "kind": "document-analysis",
        "provider": PROVIDER,
        "default_model": "pipeline",
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "single",
            "input_formats": ["pdf", "png", "jpeg", "docx", "pptx", "xlsx"],
            "capabilities": DEFAULT_CAPABILITIES,
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    cache_root = root / "_cache"
    return {
        ("document-analysis", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda model_id: _backend_model_path(root, model_id),
        ),
    }


def _backend_model_path(root: Path, model_id: str) -> Path | None:
    config_path = root / "mineru.json"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    model_paths = payload.get("models-dir") or {}
    pipeline_path = _configured_model_path(model_paths.get("pipeline"))
    vlm_path = _configured_model_path(model_paths.get("vlm"))
    if model_id == "pipeline":
        return pipeline_path
    if model_id == "vlm":
        return vlm_path
    return None


def _configured_model_path(value: object) -> Path | None:
    return Path(value).expanduser() if isinstance(value, str) and value else None


__all__ = [
    "DEFAULT_CAPABILITIES", "PROVIDER", "PROVIDERS", "SUPPORTED_MODELS",
    "model_scan_rules",
]