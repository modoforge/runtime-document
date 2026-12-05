"""Registered PP-StructureV3 runtime and environment ownership."""

from __future__ import annotations

import os

from modoforge_document_paddleocr_structure_runtime.manifest import PROVIDERS
from modoforge_document_paddleocr_structure_runtime.param import COMMANDS, PARAMS
from modoforge_runtime_common.runtime import create_runtime


RUNTIME = create_runtime(
    name="document-paddleocr-structure",
    package=__package__,
    description="Standalone PP-StructureV3 structured document analysis.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    paddlex_cache = cache_root / "paddlex"
    paddlex_cache.mkdir(parents=True, exist_ok=True)
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(paddlex_cache)
    os.environ["XDG_CACHE_HOME"] = str(cache_root / "xdg")


__all__ = ["RUNTIME", "configure_runtime_environment"]
