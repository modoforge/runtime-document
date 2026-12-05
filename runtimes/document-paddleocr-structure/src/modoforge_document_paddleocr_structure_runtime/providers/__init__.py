"""PP-StructureV3 runtime provider registry."""

from modoforge_document_paddleocr_structure_runtime.providers.paddleocr_structure import (
	PaddleOCRStructureRuntimeProvider,
)


PROVIDERS = {"paddleocr-structure": PaddleOCRStructureRuntimeProvider()}


def get_document_analysis_provider(name: str) -> PaddleOCRStructureRuntimeProvider:
	return PROVIDERS[name]


__all__ = [
	"PROVIDERS",
	"PaddleOCRStructureRuntimeProvider",
	"get_document_analysis_provider",
]
