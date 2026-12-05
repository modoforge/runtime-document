"""Static MinerU provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_document_mineru_runtime.model_assets import installed_model
from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "mineru"
# MinerU has no switch for a single capability. Only the advanced tier analyses charts.
DEFAULT_CAPABILITIES = {
    capability: {"default": default, "overridable": False}
    for capability, default in (
        ("multipage", True),
        ("layout", True),
        ("reading_order", True),
        ("tables", True),
        ("formulas", True),
        ("figures", True),
        ("charts", False),
        ("seals", True),
        ("native_text_layer", True),
        ("markdown", True),
        ("html", True),
    )
}
LATIN_LANGUAGES = (
    "af", "az-Latn", "bs", "ca", "cs", "cy", "da", "de", "es", "et", "eu",
    "fi", "fr", "ga", "gl", "hr", "hu", "id", "is", "it", "ku-Latn", "la",
    "lb", "lt", "lv", "mi", "ms", "mt", "nl", "no", "oc", "pl", "pt", "qu",
    "rm", "ro", "sr-Latn", "sk", "sl", "sq", "sv", "sw", "tl", "tr", "uz-Latn",
    "vi",
)
# Scripts read by the PP-OCRv6 recognizer that the flash and basic tiers rely on.
OCR_LANGUAGES = ("zh-Hans", "zh-Hant", "en", "ja", *LATIN_LANGUAGES)
# The language model of the standard and advanced tiers also reads Korean and Russian.
VLM_LANGUAGES = (*OCR_LANGUAGES, "ko", "ru")


def _tier(
    tier: str,
    *,
    source: str,
    capabilities: tuple[str, ...],
    recommended_for: tuple[str, ...],
    languages: tuple[str, ...],
) -> dict[str, object]:
    return {
        "id": tier,
        "status": "stable",
        "source": source,
        "source_type": "mineru_builtin",
        "license": "MinerU Open Source License",
        "model_family": "mineru-4",
        "capabilities": capabilities,
        "recommended_for": recommended_for,
        "supported_languages": languages,
    }


SUPPORTED_MODELS = (
    _tier(
        "flash",
        source="opendatalab/MinerU",
        capabilities=("layout", "reading_order", "tables", "figures", "markdown", "html"),
        recommended_for=("digital_documents", "high_throughput"),
        languages=OCR_LANGUAGES,
    ),
    _tier(
        "basic",
        source="opendatalab/MinerU",
        capabilities=(
            "layout", "reading_order", "tables", "formulas", "figures", "seals",
            "markdown", "html",
        ),
        recommended_for=("cpu", "structured_documents", "scanned_documents"),
        languages=OCR_LANGUAGES,
    ),
    _tier(
        "standard",
        source="opendatalab/MinerU2.5-Pro-2605-1.2B",
        capabilities=(
            "layout", "reading_order", "tables", "formulas", "figures", "seals",
            "markdown", "html",
        ),
        recommended_for=("complex_documents", "scientific_documents", "scanned_documents"),
        languages=VLM_LANGUAGES,
    ),
    _tier(
        "advanced",
        source="opendatalab/MinerU2.5-Pro-2605-1.2B",
        capabilities=(
            "layout", "reading_order", "tables", "formulas", "figures", "charts", "seals",
            "markdown", "html",
        ),
        recommended_for=("visual_documents", "charts"),
        languages=VLM_LANGUAGES,
    ),
)

PROVIDERS = (
    {
        "kind": "document-analysis",
        "provider": PROVIDER,
        "default_model": "standard",
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "none",
            "input_formats": ["pdf", "png", "jpeg", "docx", "pptx", "xlsx"],
            "capabilities": DEFAULT_CAPABILITIES,
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("document-analysis", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda tier: installed_model(root, tier),
        ),
    }


__all__ = [
    "DEFAULT_CAPABILITIES", "PROVIDER", "PROVIDERS", "SUPPORTED_MODELS",
    "model_scan_rules",
]
