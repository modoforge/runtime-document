"""PaddleOCR runtime provider protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class OCRRuntimeProvider(ABC):
    name: str

    @abstractmethod
    def recognize(
        self,
        *,
        input_path: Path,
        model: str,
        device: str,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def recognize_video(
        self,
        *,
        input_path: Path,
        source_stream_index: int,
        time_base: str,
        targets: list[dict[str, Any]],
        regions: list[dict[str, Any]],
        model: str,
        device: str,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def detect_video_text(
        self,
        *,
        input_path: Path,
        source_stream_index: int,
        time_base: str,
        targets: list[dict[str, Any]],
        regions: list[dict[str, Any]],
        model: str,
        device: str,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def health_check(self) -> tuple[bool, str]: ...

    @abstractmethod
    def download_model(self, *, model: str, device: str) -> None: ...


__all__ = ["OCRRuntimeProvider"]