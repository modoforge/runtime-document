"""MinerU runtime provider registry."""

from modoforge_document_mineru_runtime.providers.mineru import MinerURuntimeProvider


PROVIDERS = {"mineru": MinerURuntimeProvider()}


def get_document_analysis_provider(name: str) -> MinerURuntimeProvider:
    return PROVIDERS[name]


__all__ = ["MinerURuntimeProvider", "PROVIDERS", "get_document_analysis_provider"]