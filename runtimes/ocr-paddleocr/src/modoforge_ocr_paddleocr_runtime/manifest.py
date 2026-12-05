"""Static PaddleOCR provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_ocr_paddleocr_runtime.model_assets import V6_TIERS, installed_model, models_directory
from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "paddleocr"
LATIN_LANGUAGES = (
    "en", "af", "az-Latn", "bs", "ca", "cs", "cy", "da", "de", "es", "et", "eu", "fi",
    "fr", "ga", "gl", "hr", "hu", "id", "is", "it", "ku-Latn", "la", "lb", "lt",
    "lv", "mi", "ms", "mt", "nl", "no", "oc", "pi", "pl", "pt", "qu", "rm",
    "ro", "sr-Latn", "sk", "sl", "sq", "sv", "sw", "tl", "tr", "uz-Latn", "vi",
)
PP_OCRV6_LANGUAGES = (
    "zh-Hans", "zh-Hant", "en", "ja",
    *(language for language in LATIN_LANGUAGES if language not in {"en", "pi"}),
)
EAST_SLAVIC_LANGUAGES = ("en", "ru", "be", "uk")
ARABIC_LANGUAGES = ("en", "ar", "fa", "ug", "ur", "ps", "ku-Arab", "sd-Arab", "bal-Arab")
CYRILLIC_LANGUAGES = (
    "en", "ru", "sr-Cyrl", "be", "bg", "uk", "mn", "abq", "ady", "kbd", "av",
    "dar", "inh", "ce", "lbe", "lez", "tab",
)
DEVANAGARI_LANGUAGES = (
    "en", "hi", "mr", "ne", "bh", "mai", "ang", "bho", "mah", "sck", "new", "gom",
    "sa", "bgc",
)
# PP-OCRv6 is the default for Chinese, Japanese, English, and supported Latin scripts.
# Keep only script-specific V5 recognizers that fill gaps in PP-OCRv6 language coverage.
SUPPORTED_MODELS = (
    *(
        {
            "id": model,
            "status": "stable",
            "source": "PaddlePaddle/PaddleOCR",
            "source_type": "paddleocr_builtin",
            "license": "Apache-2.0",
            "model_family": "pp-ocr",
            "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
            "recommended_for": {
                "medium": ["video_frames", "subtitles", "scene_text"],
                "small": ["cpu", "video_frames"],
                "tiny": ["low_resource", "high_throughput"],
            }[tier],
            "supported_languages": tuple(
                lang for lang in PP_OCRV6_LANGUAGES if tier != "tiny" or lang != "ja"
            ),
        }
        for model, tier in V6_TIERS.items()
    ),
    {
        "id": "eslav_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "supported_languages": EAST_SLAVIC_LANGUAGES,
    },
    {
        "id": "arabic_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "supported_languages": ARABIC_LANGUAGES,
    },
    {
        "id": "cyrillic_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "supported_languages": CYRILLIC_LANGUAGES,
    },
    {
        "id": "devanagari_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "supported_languages": DEVANAGARI_LANGUAGES,
    },
    {
        "id": "korean_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "text_geometry"],
        "supported_languages": ("en", "ko"),
    },
    {
        "id": "th_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "text_geometry"],
        "supported_languages": ("en", "th"),
    },
    {
        "id": "el_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "text_geometry"],
        "supported_languages": ("en", "el"),
    },
    {
        "id": "te_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "text_geometry"],
        "supported_languages": ("en", "te"),
    },
    {
        "id": "ta_PP-OCRv5_mobile_rec", "status": "stable",
        "source": "PaddlePaddle/PaddleOCR", "source_type": "paddleocr_builtin",
        "license": "Apache-2.0", "model_family": "pp-ocr-v5",
        "capabilities": ["scene_text", "document_text", "text_geometry"],
        "supported_languages": ("en", "ta"),
    },
)
V5_RECOGNIZERS = frozenset(
    spec["id"] for spec in SUPPORTED_MODELS if spec["model_family"] == "pp-ocr-v5"
)

PROVIDERS = (
    {
        "kind": "ocr",
        "provider": PROVIDER,
        "default_model": "PP-OCRv6",
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "multiple",
            "capabilities": [
                "video", "video_detection", "orientation", "handwriting",
                "vertical_text", "rotated_text", "reading_order", "word_geometry",
            ],
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    cache_root = root / "_cache"
    return {
        ("ocr", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=cache_root,
            local_path_for=lambda model: installed_model(models_directory(root), model),
            custom_path_roots=(),
        ),
    }


__all__ = ["PROVIDER", "PROVIDERS", "SUPPORTED_MODELS", "V5_RECOGNIZERS", "model_scan_rules"]