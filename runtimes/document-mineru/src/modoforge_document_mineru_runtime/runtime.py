"""Registered MinerU runtime and environment ownership."""

from __future__ import annotations

import os

from modoforge_document_mineru_runtime.manifest import PROVIDERS
from modoforge_document_mineru_runtime.param import COMMANDS, PARAMS
from modoforge_runtime_common.runtime import create_runtime


RUNTIME = create_runtime(
    name="document-mineru",
    package=__package__,
    description="Standalone MinerU 3.4 document analysis runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    for directory in (cache_root / "huggingface", cache_root / "modelscope", cache_root / "xdg"):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["MODELSCOPE_CACHE"] = str(cache_root / "modelscope")
    os.environ["XDG_CACHE_HOME"] = str(cache_root / "xdg")
    os.environ["MINERU_TOOLS_CONFIG_JSON"] = str(RUNTIME.models_root / "mineru.json")


__all__ = ["RUNTIME", "configure_runtime_environment"]