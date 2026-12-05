"""Static PaddleOCR provider metadata."""

from __future__ import annotations

from pathlib import Path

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
MODEL_CACHE_DIRECTORIES = {
    "PP-OCRv6": "PP-OCRv6_medium_rec",
    "eslav_PP-OCRv5_mobile_rec": "eslav_PP-OCRv5_mobile_rec",
    "arabic_PP-OCRv5_mobile_rec": "arabic_PP-OCRv5_mobile_rec",
    "cyrillic_PP-OCRv5_mobile_rec": "cyrillic_PP-OCRv5_mobile_rec",
    "devanagari_PP-OCRv5_mobile_rec": "devanagari_PP-OCRv5_mobile_rec",
    "korean_PP-OCRv5_mobile_rec": "korean_PP-OCRv5_mobile_rec",
    "th_PP-OCRv5_mobile_rec": "th_PP-OCRv5_mobile_rec",
    "el_PP-OCRv5_mobile_rec": "el_PP-OCRv5_mobile_rec",
    "te_PP-OCRv5_mobile_rec": "te_PP-OCRv5_mobile_rec",
    "ta_PP-OCRv5_mobile_rec": "ta_PP-OCRv5_mobile_rec",
}
# PP-OCRv6 is the default for Chinese, Japanese, English, and supported Latin scripts.
# Keep only script-specific V5 recognizers that fill gaps in PP-OCRv6 language coverage.
SUPPORTED_MODELS = (
    {
        "id": "PP-OCRv6",
        "status": "stable",
        "source": "PaddlePaddle/PaddleOCR",
        "source_type": "paddleocr_builtin",
        "license": "Apache-2.0",
        "model_family": "pp-ocr",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "recommended_for": ["video_frames", "subtitles", "scene_text"],
        "supported_languages": PP_OCRV6_LANGUAGES,
    },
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
            local_path_for=lambda model_id: (
                cache_root / "paddlex" / "official_models" / MODEL_CACHE_DIRECTORIES[model_id]
                if model_id in MODEL_CACHE_DIRECTORIES
                else None
            ),
            custom_path_roots=(),
        ),
    }


__all__ = ["PROVIDER", "PROVIDERS", "SUPPORTED_MODELS", "model_scan_rules"]