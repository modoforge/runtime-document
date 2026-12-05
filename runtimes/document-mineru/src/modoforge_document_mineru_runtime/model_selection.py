"""Resolve the MinerU tier while enforcing its language-hint capability."""

from __future__ import annotations

from collections.abc import Sequence

from modoforge_document_mineru_runtime.manifest import PROVIDERS
from modoforge_runtime_common.errors import InvalidArgumentError


def resolve_model(requested_model: str | None, languages: Sequence[str] | None) -> str:
    if languages:
        raise InvalidArgumentError(
            "MinerU does not accept language hints", reason="languages_unsupported"
        )
    return requested_model or str(PROVIDERS[0]["default_model"])


__all__ = ["resolve_model"]
