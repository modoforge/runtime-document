"""Registered HPD-Parsing runtime and environment ownership."""

from __future__ import annotations

import os

from modoforge_document_paddleocr_hpd_runtime.manifest import PROVIDERS
from modoforge_document_paddleocr_hpd_runtime.param import COMMANDS, PARAMS
from modoforge_runtime_common.runtime import create_runtime


RUNTIME = create_runtime(
    name="document-paddleocr-hpd",
    package=__package__,
    description="Standalone official HPD-Parsing document analysis runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    huggingface_cache = cache_root / "huggingface"
    huggingface_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(huggingface_cache)
    os.environ["HF_HUB_CACHE"] = str(huggingface_cache / "hub")
    os.environ["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    os.environ["MAX_PATCHES_WITH_RESIZE"] = "true"


__all__ = ["RUNTIME", "configure_runtime_environment"]