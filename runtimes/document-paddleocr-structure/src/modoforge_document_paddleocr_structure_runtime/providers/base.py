"""PP-StructureV3 runtime provider protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class DocumentAnalysisRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def analyze(
        self,
        *,
        input_path: Path,
        output_dir: Path,
        model: str,
        device: str,
        languages: tuple[str, ...],
        caps: dict[str, bool] | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]: ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None: ...


__all__ = ["DocumentAnalysisRuntimeProvider"]
