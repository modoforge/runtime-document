"""Static RapidOCR provider metadata."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "rapidocr"
PP_OCRV6_LANGUAGES = (
    "zh-Hans", "zh-Hant", "en", "ja", "af", "az-Latn", "bs", "ca", "cs", "cy",
    "da", "de", "es", "et", "eu", "fi", "fr", "ga", "gl", "hr", "hu", "id",
    "is", "it", "ku-Latn", "la", "lb", "lt", "lv", "mi", "ms", "mt", "nl",
    "no", "oc", "pl", "pt", "qu", "rm", "ro", "sr-Latn", "sk", "sl", "sq",
    "sv", "sw", "fil", "tr", "uz-Latn", "vi",
)
SUPPORTED_MODELS = (
    {
        "id": "PP-OCRv6-small",
        "status": "validated",
        "bundled": True,
        "source": "RapidAI/RapidOCR",
        "source_type": "rapidocr_bundled",
        "license": "Apache-2.0",
        "model_family": "pp-ocr-v6",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "recommended_for": ["video_frames", "subtitles", "scene_text"],
        "supported_languages": PP_OCRV6_LANGUAGES,
    },
    {
        "id": "PP-OCRv6-tiny",
        "status": "validated",
        "bundled": False,
        "source": "RapidAI/RapidOCR",
        "source_type": "rapidocr_downloaded",
        "license": "Apache-2.0",
        "model_family": "pp-ocr-v6",
        "capabilities": ["scene_text", "document_text", "multilingual", "text_geometry"],
        "recommended_for": ["video_frames", "subtitle_detection", "fast_scanning"],
        "supported_languages": tuple(
            language for language in PP_OCRV6_LANGUAGES if language != "ja"
        ),
    },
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
            local_path_for=_installed_model_path,
            custom_path_roots=(),
        ),
    }


def _bundled_models_path() -> Path | None:
    spec = find_spec("rapidocr")
    if spec is None or spec.origin is None:
        return None
    models_path = Path(spec.origin).parent / "models"
    return models_path if models_path.is_dir() else None


def _installed_model_path(model_id: str) -> Path | None:
    models_path = _bundled_models_path()
    if models_path is None:
        return None
    model_type = model_id.rsplit("-", 1)[-1]
    required = (
        models_path / f"PP-OCRv6_det_{model_type}.onnx",
        models_path / f"PP-OCRv6_rec_{model_type}.onnx",
    )
    return models_path if all(path.is_file() and path.stat().st_size > 0 for path in required) else None


__all__ = ["PROVIDER", "PROVIDERS", "SUPPORTED_MODELS", "model_scan_rules"]