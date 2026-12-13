"""Environment isolation fixtures for modoforge-document-paddleocr-hpd-runtime."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

_ISOLATED_PREFIXES = ("MODOFORGE_", "HF_")
_ISOLATED_KEYS = frozenset({"XDG_CACHE_HOME", "MAX_PATCHES_WITH_RESIZE"})


def _is_isolated(key: str) -> bool:
    return key.startswith(_ISOLATED_PREFIXES) or key in _ISOLATED_KEYS


@pytest.fixture(autouse=True)
def _isolate_runtime_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[None]:
    for key in list(os.environ):
        if _is_isolated(key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    try:
        yield
    finally:
        for key in list(os.environ):
            if _is_isolated(key):
                os.environ.pop(key, None)
