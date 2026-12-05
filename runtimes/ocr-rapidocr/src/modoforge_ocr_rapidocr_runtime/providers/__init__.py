"""RapidOCR runtime provider registry."""

from modoforge_ocr_rapidocr_runtime.providers.rapidocr import RapidOCRRuntimeProvider


PROVIDERS = {"rapidocr": RapidOCRRuntimeProvider()}


def get_ocr_provider(name: str) -> RapidOCRRuntimeProvider:
    return PROVIDERS[name]


__all__ = ["PROVIDERS", "RapidOCRRuntimeProvider", "get_ocr_provider"]