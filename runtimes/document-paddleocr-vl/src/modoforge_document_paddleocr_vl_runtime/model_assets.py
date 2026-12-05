"""PaddleOCR-VL-1.8 components shared by model pulls, model scans and inference."""

import shutil
import stat
from pathlib import Path

from modoforge_runtime_common.errors import ProviderExecutionError


MODEL_ID = "PaddleOCR-VL-1.8"
PIPELINE_VERSION = "v1.8"
# Byte lengths for PaddleX 3.8, from huggingface.co/PaddlePaddle/<component>/tree/main.
FILE_SIZES = {
    "PP-DocLayoutV4": {
        "inference.json": 1_277_796,
        "inference.pdiparams": 135_557_882,
        "inference.yml": 1_482,
    },
    MODEL_ID: {
        "config.json": 2_059,
        "inference.yml": 43,
        "model.safetensors": 1_917_255_968,
    },
}


def models_directory(root: Path) -> Path:
    return root / "_cache" / "paddlex" / "official_models"


def postprocess_bundle(root: Path) -> Path:
    """Return the multi-page post-processing models used when restructuring documents."""
    return root / "_cache" / "paddlex" / "doc_postprocess" / "models"


def component_ready(directory: Path, name: str) -> bool:
    for filename, size in FILE_SIZES[name].items():
        try:
            metadata = (directory / name / filename).stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
            return False
    return True


def installed_model(root: Path) -> Path | None:
    directory = models_directory(root)
    if all(component_ready(directory, name) for name in FILE_SIZES) and _bundle_ready(root):
        return directory / MODEL_ID
    return None


def ensure_components(root: Path) -> None:
    from filelock import FileLock
    from paddlex.inference.utils.official_models import official_models

    directory = models_directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILE_SIZES:
        if component_ready(directory, name):
            continue
        with FileLock(directory / f".{name}.lock"):
            if component_ready(directory, name):
                continue
            # PaddleX treats any existing directory as a complete download.
            path = directory / name
            if path.is_symlink() or not path.is_dir():
                path.unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
            try:
                # PaddleX registers the recognizer with its parameter-count suffix.
                official_models.get_model_path(f"{name}-0.9B" if name == MODEL_ID else name)
            except Exception as exc:
                raise ProviderExecutionError(
                    f"Could not download PaddleOCR-VL model component {name}: {exc}",
                    reason="paddleocr_vl_model_download_failed",
                ) from exc
            if not component_ready(directory, name):
                raise ProviderExecutionError(
                    f"Incomplete PaddleOCR-VL model component: {name}",
                    reason="paddleocr_vl_model_incomplete",
                )
    if not _bundle_ready(root):
        _download_bundle(root)


def _bundle_ready(root: Path) -> bool:
    return (postprocess_bundle(root) / "bundle.json").is_file()


def _download_bundle(root: Path) -> None:
    from paddlex.inference.pipelines.paddleocr_vl.doc_postprocess.models import (
        ModelBundleError,
        download_official_bundle,
    )

    try:
        download_official_bundle()
    except ModelBundleError as exc:
        raise ProviderExecutionError(
            f"Could not download the PaddleOCR-VL document post-processing models: {exc}",
            reason="paddleocr_vl_model_download_failed",
        ) from exc
    if not _bundle_ready(root):
        raise ProviderExecutionError(
            "Incomplete PaddleOCR-VL document post-processing models: "
            f"{postprocess_bundle(root)}",
            reason="paddleocr_vl_model_incomplete",
        )


__all__ = [
    "FILE_SIZES",
    "MODEL_ID",
    "PIPELINE_VERSION",
    "ensure_components",
    "installed_model",
    "models_directory",
    "postprocess_bundle",
]
