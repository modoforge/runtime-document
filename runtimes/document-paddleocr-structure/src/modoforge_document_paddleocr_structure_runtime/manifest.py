"""Static PP-StructureV3 provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule, path_ready


PROVIDER = "paddleocr-structure"
LATIN_LANGUAGES = (
    "af", "az-Latn", "bs", "ca", "cs", "cy", "da", "de", "es", "et", "eu",
    "fi", "fr", "ga", "gl", "hr", "hu", "id", "is", "it", "ku-Latn", "la",
    "lb", "lt", "lv", "mi", "ms", "mt", "nl", "no", "oc", "pl", "pt", "qu",
    "rm", "ro", "sr-Latn", "sk", "sl", "sq", "sv", "sw", "tl", "tr", "uz-Latn",
    "vi",
)
PP_OCRV6_LANGUAGES = (
    "zh-Hans", "zh-Hant", "en", "ja",
    *LATIN_LANGUAGES,
)
# The tiny recognizer does not cover Japanese.
PP_OCRV6_TINY_LANGUAGES = tuple(language for language in PP_OCRV6_LANGUAGES if language != "ja")
SUPPORTED_MODELS = (
    {
        "id": "PP-OCRv6_tiny",
        "status": "stable",
        "source": "PaddlePaddle/PaddleOCR",
        "source_type": "paddleocr_builtin",
        "license": "Apache-2.0",
        "model_family": "pp-structure-v3-pp-ocr-v6",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "markdown", "html",
        ],
        "recommended_for": ["low_resource", "high_throughput"],
        "supported_languages": PP_OCRV6_TINY_LANGUAGES,
    },
    {
        "id": "PP-OCRv6_small",
        "status": "stable",
        "source": "PaddlePaddle/PaddleOCR",
        "source_type": "paddleocr_builtin",
        "license": "Apache-2.0",
        "model_family": "pp-structure-v3-pp-ocr-v6",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "markdown", "html",
        ],
        "recommended_for": ["cpu", "structured_documents", "balanced"],
        "supported_languages": PP_OCRV6_LANGUAGES,
    },
    {
        "id": "PP-OCRv6_medium",
        "status": "stable",
        "source": "PaddlePaddle/PaddleOCR",
        "source_type": "paddleocr_builtin",
        "license": "Apache-2.0",
        "model_family": "pp-structure-v3-pp-ocr-v6",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "markdown", "html",
        ],
        "recommended_for": ["accuracy", "structured_documents", "tables", "formulas"],
        "supported_languages": PP_OCRV6_LANGUAGES,
    },
)
MODEL_IDS = frozenset(str(model["id"]) for model in SUPPORTED_MODELS)

PROVIDERS = (
    {
        "kind": "document-analysis",
        "provider": PROVIDER,
        "default_model": "PP-OCRv6_small",
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "multiple",
            "input_formats": ["pdf", "png", "jpeg", "tiff", "bmp", "webp"],
            "capabilities": {
                "multipage": {"default": True, "overridable": False},
                "layout": {"default": True, "overridable": False},
                "reading_order": {"default": True, "overridable": False},
                "tables": {"default": True, "overridable": True},
                "formulas": {"default": True, "overridable": True},
                "figures": {"default": True, "overridable": False},
                "charts": {"default": False, "overridable": True},
                "seals": {"default": False, "overridable": True},
                "markdown": {"default": True, "overridable": False},
                "html": {"default": True, "overridable": False},
            },
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    cache_root = root / "_cache"
    return {
        ("document-analysis", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda model_id: _ocr_model_path(cache_root, model_id),
            custom_path_roots=(),
        ),
    }


def _ocr_model_path(cache_root: Path, model_id: str) -> Path | None:
    if model_id not in MODEL_IDS:
        return None
    models_root = cache_root / "paddlex" / "official_models"
    detection_path = models_root / f"{model_id}_det"
    recognition_path = models_root / f"{model_id}_rec"
    return recognition_path if path_ready(detection_path) and path_ready(recognition_path) else None


__all__ = ["PROVIDER", "PROVIDERS", "SUPPORTED_MODELS", "model_scan_rules"]
