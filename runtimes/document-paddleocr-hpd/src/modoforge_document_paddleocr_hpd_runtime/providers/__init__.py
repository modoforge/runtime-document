"""HPD-Parsing runtime provider registry."""

from modoforge_document_paddleocr_hpd_runtime.providers.hpd import (
    HPDParsingRuntimeProvider,
)


PROVIDERS = {"paddleocr-hpd": HPDParsingRuntimeProvider()}


def get_document_analysis_provider(name: str) -> HPDParsingRuntimeProvider:
    return PROVIDERS[name]


__all__ = ["HPDParsingRuntimeProvider", "PROVIDERS", "get_document_analysis_provider"]