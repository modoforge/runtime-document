"""PaddleOCR-VL runtime provider registry."""

from modoforge_document_paddleocr_vl_runtime.providers.paddleocr_vl import (
    PaddleOCRVLRuntimeProvider,
)


PROVIDERS = {"paddleocr-vl": PaddleOCRVLRuntimeProvider()}


def get_document_analysis_provider(name: str) -> PaddleOCRVLRuntimeProvider:
    return PROVIDERS[name]


__all__ = ["PROVIDERS", "PaddleOCRVLRuntimeProvider", "get_document_analysis_provider"]