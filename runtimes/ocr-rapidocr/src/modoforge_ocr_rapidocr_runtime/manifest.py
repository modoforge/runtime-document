"""Static RapidOCR provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_ocr_rapidocr_runtime.model_assets import V6_TIERS, installed_model
from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "rapidocr"
PP_OCRV6_LANGUAGES = (
    "zh-Hans", "zh-Hant", "en", "ja", "af", "az-Latn", "bs", "ca", "cs", "cy",
    "da", "de", "es", "et", "eu", "fi", "fr", "ga", "gl", "hr", "hu", "id",
    "is", "it", "ku-Latn", "la", "lb", "lt", "lv", "mi", "ms", "mt", "nl",
    "no", "oc", "pl", "pt", "qu", "rm", "ro", "sr-Latn", "sk", "sl", "sq",
    "sv", "sw", "fil", "tr", "uz-Latn", "vi",
)
EAST_SLAVIC_LANGUAGES = ("en", "ru", "be", "uk")
CYRILLIC_LANGUAGES = (
    "en", "ru", "sr-Cyrl", "be", "bg", "uk", "mn", "abq", "ady", "kbd", "av",
    "dar", "inh", "ce", "lbe", "lez", "tab",
)
DEVANAGARI_LANGUAGES = (
    "en", "hi", "mr", "ne", "bh", "mai", "ang", "bho", "mah", "sck", "new", "gom",
    "sa", "bgc",
)
V5_LANGUAGES = {
    "eslav_PP-OCRv5_mobile_rec": EAST_SLAVIC_LANGUAGES,
    "cyrillic_PP-OCRv5_mobile_rec": CYRILLIC_LANGUAGES,
    "devanagari_PP-OCRv5_mobile_rec": DEVANAGARI_LANGUAGES,
    "korean_PP-OCRv5_mobile_rec": ("en", "ko"),
    "th_PP-OCRv5_mobile_rec": ("en", "th"),
    "el_PP-OCRv5_mobile_rec": ("en", "el"),
    "te_PP-OCRv5_mobile_rec": ("en", "te"),
    "ta_PP-OCRv5_mobile_rec": ("en", "ta"),
}
# PP-OCRv6 covers Chinese, Japanese, English and Latin scripts. Script-specific
# PP-OCRv5 recognizers fill the remaining gaps and run behind the small v6 detector.
SUPPORTED_MODELS = (
    *(
        {
            "id": model,
            "status": "validated",
            "bundled": tier == "small",
            "source": "RapidAI/RapidOCR",
            "source_type": "rapidocr_bundled" if tier == "small" else "rapidocr_downloaded",
            "license": "Apache-2.0",
            "model_family": "pp-ocr-v6",
            "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
            "recommended_for": {
                "tiny": ["video_frames", "subtitle_detection", "fast_scanning"],
                "small": ["video_frames", "subtitles", "scene_text"],
                "medium": ["document_text", "scene_text", "high_accuracy"],
            }[tier],
            "supported_languages": tuple(
                language for language in PP_OCRV6_LANGUAGES if tier != "tiny" or language != "ja"
            ),
        }
        for model, tier in V6_TIERS.items()
    ),
    *(
        {
            "id": model,
            "status": "validated",
            "bundled": False,
            "source": "RapidAI/RapidOCR",
            "source_type": "rapidocr_downloaded",
            "license": "Apache-2.0",
            "model_family": "pp-ocr-v5",
            "capabilities": [
                "scene_text", "document_text",
                *(["multilingual"] if len(languages) > 2 else []),
                "text_geometry",
            ],
            "supported_languages": languages,
        }
        for model, languages in V5_LANGUAGES.items()
    ),
)

PROVIDERS = (
    {
        "kind": "ocr",
        "provider": PROVIDER,
        "default_model": "PP-OCRv6-small",
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "multiple",
            "capabilities": [
                "video", "video_detection", "handwriting", "vertical_text", "rotated_text",
                "reading_order", "word_geometry",
            ],
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("ocr", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model: installed_model(root, model),
            custom_path_roots=(),
        ),
    }


__all__ = ["PROVIDER", "PROVIDERS", "SUPPORTED_MODELS", "model_scan_rules"]
