"""Static PaddleOCR-VL provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_document_paddleocr_vl_runtime.model_assets import MODEL_ID, installed_model
from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "paddleocr-vl"
DEFAULT_CAPABILITIES = {
    "multipage": {"default": True, "overridable": False},
    "layout": {"default": True, "overridable": True},
    "reading_order": {"default": True, "overridable": False},
    "tables": {"default": True, "overridable": False},
    "formulas": {"default": True, "overridable": False},
    "figures": {"default": True, "overridable": False},
    "charts": {"default": False, "overridable": True},
    "seals": {"default": False, "overridable": True},
    "markdown": {"default": True, "overridable": False},
    "html": {"default": True, "overridable": False},
}
SUPPORTED_MODELS = (
    {
        "id": MODEL_ID,
        "status": "stable",
        "source": f"PaddlePaddle/{MODEL_ID}",
        "source_type": "paddleocr_builtin",
        "license": "Apache-2.0",
        "model_family": "paddleocr-vl",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "charts", "seals",
            "markdown", "html", "cross_page_restructure",
        ],
        "recommended_for": ["complex_documents", "multilingual_documents", "long_documents"],
        "supported_languages": ["zh", "en"],
    },
)

PROVIDERS = (
    {
        "kind": "document-analysis",
        "provider": PROVIDER,
        "default_model": MODEL_ID,
        "supported_models": SUPPORTED_MODELS,
        "features": {
            "language_hints": "none",
            "input_formats": ["pdf", "png", "jpeg", "tiff", "bmp", "webp"],
            "capabilities": DEFAULT_CAPABILITIES,
        },
    },
)


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {
        ("document-analysis", PROVIDER): ModelScanRule(
            domain_root=root,
            cache_root=root / "_cache",
            local_path_for=lambda model: installed_model(root) if model == MODEL_ID else None,
            custom_path_roots=(),
        ),
    }


__all__ = [
    "DEFAULT_CAPABILITIES", "PROVIDER", "PROVIDERS", "SUPPORTED_MODELS",
    "model_scan_rules",
]