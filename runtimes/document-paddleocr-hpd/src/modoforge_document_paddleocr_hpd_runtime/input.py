"""Render supported documents to ordered RGB page images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modoforge_document_paddleocr_hpd_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)


@dataclass(frozen=True, slots=True)
class RenderedPage:
    index: int
    path: Path
    width: int
    height: int


def render_pages(source: Path, output_dir: Path) -> list[RenderedPage]:
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".pdf":
        return _render_pdf(source, pages_dir)
    if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        raise InvalidArgumentError(
            f"unsupported document format: {source.suffix}",
            reason="unsupported_input_format",
        )
    image_module, image_ops, image_sequence = _pillow()
    with image_module.open(source) as image:
        pages = []
        for index, frame in enumerate(image_sequence.Iterator(image)):
            frame = image_ops.exif_transpose(frame).convert("RGB")
            target = pages_dir / f"page-{index + 1:04d}.png"
            frame.save(target, format="PNG")
            pages.append(RenderedPage(index, target, frame.width, frame.height))
        return pages


def _render_pdf(source: Path, pages_dir: Path) -> list[RenderedPage]:
    try:
        import fitz
    except (ImportError, ModuleNotFoundError) as exc:
        raise MissingDependencyError(
            "PyMuPDF is required to render PDF pages",
            reason="pdf_dependency_missing",
        ) from exc
    document = fitz.open(source)
    try:
        pages = []
        scale = 200 / 72
        for index, page in enumerate(document):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            target = pages_dir / f"page-{index + 1:04d}.png"
            pixmap.save(target)
            pages.append(RenderedPage(index, target, pixmap.width, pixmap.height))
        return pages
    finally:
        document.close()


def _pillow():
    try:
        from PIL import Image, ImageOps, ImageSequence
    except (ImportError, ModuleNotFoundError) as exc:
        raise MissingDependencyError(
            "Pillow is required to read document images",
            reason="image_dependency_missing",
        ) from exc
    return Image, ImageOps, ImageSequence


__all__ = ["RenderedPage", "render_pages"]