"""Static HPD-Parsing provider metadata."""

from __future__ import annotations

from pathlib import Path

from modoforge_runtime_common.model_scan import ModelScanRule


PROVIDER = "paddleocr-hpd"
MODEL_ID = "HPD-Parsing"
MODEL_REPOSITORY = "PaddlePaddle/HPD-Parsing"
DEFAULT_CAPABILITIES = {
    capability: {"default": True, "overridable": False}
    for capability in (
        "multipage", "layout", "reading_order", "tables", "formulas", "figures",
        "charts", "seals", "markdown", "html",
    )
}
SUPPORTED_MODELS = (
    {
        "id": MODEL_ID,
        "status": "stable",
        "source": MODEL_REPOSITORY,
        "revision": "main",
        "source_type": "huggingface",
        "license": "Apache-2.0",
        "model_family": "hpd-parsing",
        "capabilities": [
            "layout", "reading_order", "tables", "formulas", "figures",
            "charts", "seals", "markdown", "html",
            "hierarchical_parallel_decoding", "p-mtp",
        ],
        "recommended_for": [
            "high_throughput", "complex_documents", "chinese_documents",
            "formula_documents",
        ],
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
            local_path_for=lambda model_id: root / MODEL_ID if model_id == MODEL_ID else None,
            cache_kinds=("huggingface",),
            custom_path_roots=(),
        ),
    }


__all__ = [
    "DEFAULT_CAPABILITIES", "MODEL_ID", "MODEL_REPOSITORY", "PROVIDER",
    "PROVIDERS", "SUPPORTED_MODELS", "model_scan_rules",
]