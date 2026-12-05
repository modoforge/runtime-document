"""MinerU model repositories shared by model pulls, model scans and analysis."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from modoforge_document_mineru_runtime.device import small_backend, vlm_engine
from modoforge_document_mineru_runtime.mineru_kit import require_mineru_kit
from modoforge_runtime_common.errors import ProviderExecutionError


# MinerU defines model repositories for two tiers; flash and advanced reuse them.
REPOSITORY_TIERS = {
    "flash": "basic", "basic": "basic", "standard": "standard", "advanced": "standard",
}
DOWNLOAD_SOURCES = ("auto", "modelscope")


def models_directory(root: Path) -> Path:
    return root / "models"


def required_repos(tier: str) -> tuple[Any, ...]:
    """Return the MinerU repositories this installation needs for a tier."""
    from mineru.model.registry import model_repos_for_tier

    return model_repos_for_tier(
        REPOSITORY_TIERS[tier], small_backend=small_backend(), vlm_engine=vlm_engine()
    )


def installed_model(root: Path, tier: str) -> Path | None:
    """Return the path that holds a tier's models once all of them are complete."""
    repos = required_repos(tier)
    if not all(_complete(repo) for repo in repos):
        return None
    # Every tier needs the small-model bundle. A tier that needs nothing else reports the whole
    # models directory, so removing it also removes the language model that depends on it.
    return repos[-1].local_dir() if len(repos) > 1 else models_directory(root)


def ensure_models(root: Path, tier: str) -> None:
    """Download the repositories of a tier that are not complete yet."""
    from filelock import FileLock

    executable = require_mineru_kit()
    for repo in required_repos(tier):
        # MinerU refreshes a repository on every download, during which it is unusable, so a
        # repository that another process completed while this one waited is left alone.
        with FileLock(root / f".{repo.name}.lock"):
            if not _complete(repo):
                _download(executable, repo.name)


def _complete(repo: Any) -> bool:
    from mineru.model.download import verify_model_repo

    return verify_model_repo(repo).ready


def _download(executable: str, repository: str) -> None:
    for source in DOWNLOAD_SOURCES:
        # Analysis prints its result on stdout, so the downloader reports on stderr.
        completed = subprocess.run(
            [executable, "models", "download", repository, "--source", source],
            check=False,
            stdout=sys.stderr,
        )
        if completed.returncode == 0:
            return
    raise ProviderExecutionError(
        f"could not download {repository} from {' or '.join(DOWNLOAD_SOURCES)}",
        reason="mineru_model_download_failed",
    )


__all__ = ["ensure_models", "installed_model", "models_directory", "required_repos"]
