"""The provider served by the FireRed-OCR runtime."""

from modoforge_document_firered_ocr_runtime.providers.firered import FireRedOCRRuntimeProvider

from modoforge_runtime_common.model_command import ModelDownload


DOCUMENT_PROVIDER = FireRedOCRRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    DOCUMENT_PROVIDER.download_model(model=request.model)


__all__ = ["DOCUMENT_PROVIDER", "FireRedOCRRuntimeProvider", "download_model"]
