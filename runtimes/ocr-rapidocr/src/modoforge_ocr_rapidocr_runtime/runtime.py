"""Registered RapidOCR runtime."""

from modoforge_ocr_rapidocr_runtime.manifest import PROVIDERS
from modoforge_ocr_rapidocr_runtime.param import COMMANDS, PARAMS
from modoforge_runtime_common.runtime import create_runtime


RUNTIME = create_runtime(
    name="ocr-rapidocr",
    package=__package__,
    description="Standalone RapidOCR scene and document text recognition.",
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    cache_root.mkdir(parents=True, exist_ok=True)


__all__ = ["RUNTIME", "configure_runtime_environment"]