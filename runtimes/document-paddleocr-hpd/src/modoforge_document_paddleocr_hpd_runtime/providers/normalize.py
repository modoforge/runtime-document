"""Normalize official HPD block streams to the public wire contract."""

from __future__ import annotations

import re
from pathlib import Path

from modoforge_document_paddleocr_hpd_runtime.input import RenderedPage


_BLOCK_PATTERN = re.compile(
    r"<BLOCK>\s*(\w+)\s*\[([^\]]*)\]\s*(?:<CHILD>)?(.*?)(?=<BLOCK>|\Z)",
    re.DOTALL,
)
_FORMULA_TYPES = {"formula", "display_formula", "inline_formula", "equation"}
_NON_TEXT_RESPONSES = {
    "[Non-Text]",
    "The image is too blurry to recognize any text content.",
    (
        "The image contains no text or characters. It is a graphical element "
        "(a horizontal line with a vertical line) and does not contain any chart, "
        "graph, or data points that can be extracted. Therefore, the correct OCR "
        "output is an empty string."
    ),
}


def normalize_document(
    page_outputs: list[str],
    pages: list[RenderedPage],
    *,
    source_path: Path,
    model: str,
    artifact_dir: Path,
) -> dict:
    normalized_pages = []
    markdown_pages = []
    html_tables = []
    all_text = []
    for page, output in zip(pages, page_outputs, strict=True):
        blocks = _parse_blocks(output, page.index)
        markdown = "\n\n".join(
            block["markdown"] for block in blocks if block["markdown"]
        )
        markdown_pages.append(markdown)
        all_text.extend(block["text"] for block in blocks if block["text"])
        html_tables.extend(block["html"] for block in blocks if block["html"])
        (artifact_dir / f"page-{page.index + 1:04d}.md").write_text(markdown, encoding="utf-8")
        (artifact_dir / f"page-{page.index + 1:04d}.hpd.txt").write_text(output, encoding="utf-8")
        normalized_pages.append({
            "index": page.index,
            "width": page.width,
            "height": page.height,
            "unit": "pixel",
            "orientation": None,
            "blocks": blocks,
            "raw": {"hpd_output": output},
        })
    return {
        "source_path": str(source_path),
        "pages": normalized_pages,
        "text": "\n\n".join(all_text),
        "provider": "paddleocr-hpd",
        "model": model,
        "markdown": "\n\n".join(markdown_pages),
        "html": "\n".join(html_tables) or None,
        "artifacts": _artifacts(artifact_dir),
        "warnings": ["geometry_coordinate_space_unspecified"],
        "raw": {"coordinate_space": "normalized_unspecified"},
    }


def _parse_blocks(output: str, page_index: int) -> list[dict]:
    blocks = []
    for reading_order, (block_type, coordinates, content) in enumerate(
        _BLOCK_PATTERN.findall(output)
    ):
        text = _clean_content(content)
        normalized_type = block_type.lower()
        if normalized_type in {"chart", "seal"}:
            text = ""
        coordinate_values = _coordinates(coordinates)
        blocks.append({
            "id": f"page-{page_index}-block-{reading_order}",
            "type": normalized_type,
            "page_index": page_index,
            "polygon": None,
            "text": text,
            "markdown": text or None,
            "html": text if normalized_type == "table" and text.startswith("<table") else None,
            "latex": text if normalized_type in _FORMULA_TYPES else None,
            "confidence": None,
            "reading_order": reading_order,
            "parent_id": None,
            "children": [],
            "table_cells": [],
            "metadata": {
                "normalized_bbox": coordinate_values,
                "coordinate_space": "normalized_unspecified",
            },
        })
    return blocks


def _clean_content(value: str) -> str:
    content = re.sub(r"<(?:FORK|CHILD|BLOCK)>", "", value).strip()
    return "" if content in _NON_TEXT_RESPONSES else content


def _coordinates(value: str) -> list[int]:
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError:
        return []


def _artifacts(root: Path) -> list[dict[str, str]]:
    media_types = {".png": "image/png", ".md": "text/markdown", ".txt": "text/plain"}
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