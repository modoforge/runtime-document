"""Pinned HPD-Parsing model files shared by model pulls, model scans and inference."""

import stat
from pathlib import Path

from modoforge_runtime_common.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)


MODEL_REPOSITORY = "PaddlePaddle/HPD-Parsing"
MODEL_REVISION = "91de80054c23ab4238e3d7073fa2b83c2a7e301e"
# Byte lengths of the main and P-MTP speculative weights at MODEL_REVISION.
FILE_SIZES = {
    "config.json": 3_412,
    "model.safetensors": 2_143_907_448,
    "P-MTP/config.json": 73,
    "P-MTP/model.safetensors": 644_361_256,
}


def model_directory(root: Path) -> Path:
    return root / "HPD-Parsing"


def installed_model(root: Path) -> Path | None:
    directory = model_directory(root)
    if all(_has_size(directory / name, size) for name, size in FILE_SIZES.items()):
        return directory
    return None


def ensure_model(root: Path) -> Path:
    """Download the pinned revision unless its weights are already complete."""
    directory = installed_model(root)
    if directory is not None:
        return directory
    try:
        from huggingface_hub import snapshot_download
    except (ImportError, ModuleNotFoundError) as exc:
        raise MissingDependencyError(
            "huggingface-hub is required to download HPD-Parsing",
            reason="hpd_download_dependency_missing",
        ) from exc
    directory = model_directory(root)
    # The hub client keeps any existing file, so drop partial weights first.
    for name, size in FILE_SIZES.items():
        if not _has_size(directory / name, size):
            (directory / name).unlink(missing_ok=True)
    try:
        snapshot_download(
            repo_id=MODEL_REPOSITORY, revision=MODEL_REVISION, local_dir=directory
        )
    except Exception as exc:
        raise ProviderExecutionError(
            f"Could not download HPD-Parsing: {exc}", reason="hpd_model_download_failed"
        ) from exc
    if installed_model(root) is None:
        raise ProviderExecutionError(
            f"Incomplete HPD-Parsing model: {directory}", reason="hpd_model_incomplete"
        )
    return directory


def _has_size(path: Path, size: int) -> bool:
    try:
        metadata = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISREG(metadata.st_mode) and metadata.st_size == size


__all__ = [
    "FILE_SIZES",
    "MODEL_REPOSITORY",
    "MODEL_REVISION",
    "ensure_model",
    "installed_model",
    "model_directory",
]
