"""The provider served by the HPD-Parsing runtime."""

from modoforge_document_paddleocr_hpd_runtime.providers.hpd import HPDParsingRuntimeProvider

from modoforge_runtime_common.model_command import ModelDownload


DOCUMENT_PROVIDER = HPDParsingRuntimeProvider()


def download_model(request: ModelDownload) -> None:
    DOCUMENT_PROVIDER.download_model(model=request.model)


__all__ = ["DOCUMENT_PROVIDER", "HPDParsingRuntimeProvider", "download_model"]
