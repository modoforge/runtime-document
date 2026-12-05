"""Normalize FireRed-OCR Markdown to the public wire contract."""

from __future__ import annotations

import re
from pathlib import Path

from modoforge_document_firered_ocr_runtime.input import RenderedPage


_TABLE_PATTERN = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)


def normalize_document(
    page_outputs: list[str], pages: list[RenderedPage], *, source_path: Path,
    model: str, artifact_dir: Path,
) -> dict:
    normalized_pages = []
    markdown_pages = []
    tables = []
    for page, output in zip(pages, page_outputs, strict=True):
        markdown = output.strip()
        markdown_pages.append(markdown)
        tables.extend(_TABLE_PATTERN.findall(markdown))
        markdown_path = artifact_dir / f"page-{page.index + 1:04d}.md"
        markdown_path.write_text(markdown, encoding="utf-8")
        normalized_pages.append({
            "index": page.index,
            "width": page.width,
            "height": page.height,
            "unit": "pixel",
            "orientation": None,
            "blocks": [{
                "id": f"page-{page.index}-document",
                "type": "document",
                "page_index": page.index,
                "polygon": None,
                "text": markdown,
                "markdown": markdown or None,
                "html": None,
                "latex": None,
                "confidence": None,
                "reading_order": 0,
                "parent_id": None,
                "children": [],
                "table_cells": [],
                "metadata": {"geometry_available": False},
            }],
            "raw": {"markdown": markdown},
        })
    return {
        "source_path": str(source_path),
        "pages": normalized_pages,
        "text": "\n\n".join(markdown_pages),
        "provider": "firered-ocr",
        "model": model,
        "markdown": "\n\n".join(markdown_pages),
        "html": "\n".join(tables) or None,
        "artifacts": _artifacts(artifact_dir),
        "warnings": ["geometry_unavailable"],
        "raw": {},
    }


def _artifacts(root: Path) -> list[dict[str, str]]:
    media_types = {".png": "image/png", ".md": "text/markdown"}
    return [
        {
            "kind": path.suffix.removeprefix(".") or "file",
            "path": str(path),
            "media_type": media_types.get(path.suffix.lower(), "application/octet-stream"),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


__all__ = ["normalize_document"]