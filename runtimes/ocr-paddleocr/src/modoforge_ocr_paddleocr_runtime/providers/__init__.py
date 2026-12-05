"""PaddleOCR runtime provider registry."""

from modoforge_ocr_paddleocr_runtime.providers.paddleocr import PaddleOCRRuntimeProvider


PROVIDERS = {"paddleocr": PaddleOCRRuntimeProvider()}


def get_ocr_provider(name: str) -> PaddleOCRRuntimeProvider:
    return PROVIDERS[name]


__all__ = ["PROVIDERS", "PaddleOCRRuntimeProvider", "get_ocr_provider"]