"""Registered MinerU runtime and environment ownership."""

from __future__ import annotations

import os

from modoforge_document_mineru_runtime.device import small_backend, vlm_engine
from modoforge_document_mineru_runtime.manifest import PROVIDERS
from modoforge_document_mineru_runtime.model_assets import models_directory
from modoforge_document_mineru_runtime.param import COMMANDS, PARAMS
from modoforge_runtime_common.runtime import create_runtime


RUNTIME = create_runtime(
    name="document-mineru",
    package=__package__,
    description="Standalone MinerU document analysis runtime.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    """Make MinerU depend on this runtime's settings only.

    MinerU reads MINERU_* variables before its config file, so inherited ones are dropped and
    every setting that selects models, backends or remote services is set here.
    """
    root = RUNTIME.models_root
    cache_root = root / "_cache"
    for directory in (cache_root / "huggingface", cache_root / "modelscope", cache_root / "xdg"):
        directory.mkdir(parents=True, exist_ok=True)
    for name in [name for name in os.environ if name.startswith("MINERU_")]:
        del os.environ[name]
    os.environ.update({
        "HF_HOME": str(cache_root / "huggingface"),
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
        "XDG_CACHE_HOME": str(cache_root / "xdg"),
        "MINERU_HOME": str(root),
        "MINERU_MODEL_BASE_DIR": str(models_directory(root)),
        "MINERU_MODEL_SMALL_BACKEND": small_backend(),
        "MINERU_MODEL_VLM_ENGINE": vlm_engine(),
        "MINERU_MODEL_VLM_SERVER_URL": "",
        "MINERU_LLM_AIDED_FEATURES_TITLE_LEVELING": "false",
        "MINERU_LLM_AIDED_FEATURES_CROSS_PAGE_TABLE_CELL_MERGE": "false",
        "MINERU_UPDATE_CHECK_ENABLED": "false",
        "MINERU_LANG": "en",
    })


__all__ = ["RUNTIME", "configure_runtime_environment"]
