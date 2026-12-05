"""FireRed-OCR runtime provider registry."""

from modoforge_document_firered_ocr_runtime.providers.firered import FireRedOCRRuntimeProvider


PROVIDERS = {"firered-ocr": FireRedOCRRuntimeProvider()}


def get_document_analysis_provider(name: str) -> FireRedOCRRuntimeProvider:
    return PROVIDERS[name]


__all__ = ["FireRedOCRRuntimeProvider", "PROVIDERS", "get_document_analysis_provider"]