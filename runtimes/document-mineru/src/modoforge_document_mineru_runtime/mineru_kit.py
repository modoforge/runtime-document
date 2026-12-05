"""Locate the MinerU command-line tool installed next to this runtime."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from modoforge_runtime_common.errors import MissingDependencyError


def find_mineru_kit() -> str | None:
    executable = Path(sys.executable).parent / "mineru-kit"
    if executable.is_file() and os.access(executable, os.X_OK):
        return str(executable)
    return shutil.which("mineru-kit")


def require_mineru_kit() -> str:
    executable = find_mineru_kit()
    if executable is None:
        raise MissingDependencyError(
            "MinerU is not installed: mineru-kit not found", reason="mineru_dependency_missing"
        )
    return executable


__all__ = ["find_mineru_kit", "require_mineru_kit"]
