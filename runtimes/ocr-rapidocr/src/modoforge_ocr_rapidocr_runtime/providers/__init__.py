"""The provider served by the RapidOCR runtime."""

from modoforge_ocr_rapidocr_runtime.providers.rapidocr import RapidOCRRuntimeProvider

from modoforge_runtime_common.model_command import ModelDownload


OCR_PROVIDER = RapidOCRRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    OCR_PROVIDER.download_model(model=request.model)


__all__ = ["OCR_PROVIDER", "RapidOCRRuntimeProvider", "download_model"]
