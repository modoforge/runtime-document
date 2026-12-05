"""The provider served by the MinerU runtime."""

from modoforge_document_mineru_runtime.providers.mineru import MinerURuntimeProvider

from modoforge_runtime_common.model_command import ModelDownload


DOCUMENT_PROVIDER = MinerURuntimeProvider()


def download_model(request: ModelDownload) -> None:
    DOCUMENT_PROVIDER.download_model(model=request.model)


__all__ = ["DOCUMENT_PROVIDER", "MinerURuntimeProvider", "download_model"]
