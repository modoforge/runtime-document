"""The provider served by the PaddleOCR-VL runtime."""

from modoforge_document_paddleocr_vl_runtime.providers.paddleocr_vl import (
    PaddleOCRVLRuntimeProvider,
)

from modoforge_runtime_common.model_command import ModelDownload


DOCUMENT_PROVIDER = PaddleOCRVLRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    DOCUMENT_PROVIDER.download_model(model=request.model)


__all__ = ["DOCUMENT_PROVIDER", "PaddleOCRVLRuntimeProvider", "download_model"]
