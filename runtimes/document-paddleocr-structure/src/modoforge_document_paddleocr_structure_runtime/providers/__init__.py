"""The provider served by the PP-StructureV3 runtime."""

from modoforge_document_paddleocr_structure_runtime.device import resolve_device
from modoforge_document_paddleocr_structure_runtime.providers.paddleocr_structure import (
    PaddleOCRStructureRuntimeProvider,
)

from modoforge_runtime_common.model_command import ModelDownload


DOCUMENT_PROVIDER = PaddleOCRStructureRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    """Download by building the pipeline on the device ``auto`` selects."""
    DOCUMENT_PROVIDER.download_model(model=request.model, device=resolve_device("auto"))


__all__ = ["DOCUMENT_PROVIDER", "PaddleOCRStructureRuntimeProvider", "download_model"]
