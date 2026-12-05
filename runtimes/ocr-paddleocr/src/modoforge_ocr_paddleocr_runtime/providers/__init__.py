"""The provider served by the PaddleOCR runtime."""

from modoforge_ocr_paddleocr_runtime.device import resolve_device
from modoforge_ocr_paddleocr_runtime.providers.paddleocr import PaddleOCRRuntimeProvider

from modoforge_runtime_common.model_command import ModelDownload


OCR_PROVIDER = PaddleOCRRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    """Download by building the pipeline on the device ``auto`` selects."""
    OCR_PROVIDER.download_model(model=request.model, device=resolve_device("auto"))


__all__ = ["OCR_PROVIDER", "PaddleOCRRuntimeProvider", "download_model"]
