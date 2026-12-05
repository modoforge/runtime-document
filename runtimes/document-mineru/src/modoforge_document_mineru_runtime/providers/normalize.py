"""Normalize MinerU content-list output to the document-analysis wire contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any


# MinerU reports content-list boxes on a 0-1000 grid for every page.
CONTENT_LIST_COORDINATE_SIZE = 1000.0


def normalize_content_list(
    items: list[dict[str, Any]],
    *,
    source_path: Path,
    model: str,
    markdown: str,
    artifacts: list[dict[str, str]],
    raw_files: dict[str, Any],
) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for reading_order, item in enumerate(items):
        grouped.setdefault(item["page_idx"], []).append(_normalize_block(item, reading_order))

    pages = [
        {
            "index": page_index,
            "width": CONTENT_LIST_COORDINATE_SIZE,
            "height": CONTENT_LIST_COORDINATE_SIZE,
            "unit": "normalized",
            "orientation": None,
            "blocks": grouped.get(page_index, []),
            "raw": None,
        }
        for page_index in range(max(grouped, default=-1) + 1)
    ]
    blocks = [block for page in pages for block in page["blocks"]]
    return {
        "source_path": str(source_path),
        "pages": pages,
        "text": "\n\n".join(block["text"] for block in blocks if block["text"]),
        "provider": "mineru",
        "model": model,
        "markdown": markdown,
        "html": "\n".join(block["html"] for block in blocks if block["html"]) or None,
        "artifacts": artifacts,
        "warnings": [],
        "raw": raw_files,
    }


def _normalize_block(item: dict[str, Any], reading_order: int) -> dict[str, Any]:
    item_type = item["type"]
    page_index = item["page_idx"]
    return {
        "id": f"page-{page_index}-block-{reading_order}",
        "type": item_type,
        "page_index": page_index,
        "polygon": _polygon(item.get("bbox")),
        "text": _block_text(item, item_type),
        "markdown": None,
        "html": item.get("table_body") or None,
        "latex": item.get("text") if item_type == "equation" else None,
        "confidence": None,
        "reading_order": reading_order,
        "parent_id": None,
        "children": [],
        "table_cells": [],
        "metadata": {
            key: value
            for key, value in item.items()
            if key not in {"bbox", "page_idx", "text", "type", "table_body"}
        },
    }


def _block_text(item: dict[str, Any], item_type: str) -> str:
    if item_type == "table":
        return "\n".join(item["table_caption"])
    if item_type == "code":
        return item["code_body"]
    if item_type in {"list", "index"}:
        return "\n".join(item["list_items"])
    if item_type in {"image", "chart"}:
        # The advanced tier describes images and charts in "content".
        return "\n".join(filter(None, [*item[f"{item_type}_caption"], item.get("content")]))
    return item.get("text", "")


def _polygon(bbox: list[int] | None) -> list[list[float]] | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = (max(0.0, float(value)) for value in bbox)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


__all__ = ["CONTENT_LIST_COORDINATE_SIZE", "normalize_content_list"]
