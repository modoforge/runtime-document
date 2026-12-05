"""Normalize MinerU 3.4 content-list output to the document-analysis wire contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any


CONTENT_LIST_COORDINATE_SIZE = 1000.0


def normalize_content_list(
    items: list[dict[str, Any]],
    *,
    source_path: Path,
    model: str,
    markdown: str | None,
    artifacts: list[dict[str, str]],
    raw_files: dict[str, Any],
) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for reading_order, item in enumerate(items):
        page_index = _non_negative_int(item.get("page_idx"), 0)
        grouped.setdefault(page_index, []).append(
            _normalize_block(item, page_index=page_index, reading_order=reading_order)
        )

    last_page = max(grouped, default=-1)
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
        for page_index in range(last_page + 1)
    ]
    text = "\n\n".join(
        block["text"]
        for page in pages
        for block in page["blocks"]
        if block["text"]
    )
    html = "\n".join(
        block["html"]
        for page in pages
        for block in page["blocks"]
        if block["html"]
    ) or None
    return {
        "source_path": str(source_path),
        "pages": pages,
        "text": text,
        "provider": "mineru",
        "model": model,
        "markdown": markdown,
        "html": html,
        "artifacts": artifacts,
        "warnings": [],
        "raw": raw_files,
    }


def _normalize_block(
    item: dict[str, Any], *, page_index: int, reading_order: int
) -> dict[str, Any]:
    item_type = str(item.get("type") or "unknown")
    text = _block_text(item, item_type)
    html = _optional_string(item.get("table_body")) if item_type == "table" else None
    latex = _formula_value(item) if item_type in {"equation", "formula", "interline_equation"} else None
    metadata = {
        str(key): value
        for key, value in item.items()
        if key not in {"bbox", "page_idx", "text", "type", "table_body", "latex"}
    }
    return {
        "id": f"page-{page_index}-block-{reading_order}",
        "type": item_type,
        "page_index": page_index,
        "polygon": _polygon(item.get("bbox")) or None,
        "text": text,
        "markdown": None,
        "html": html,
        "latex": latex,
        "confidence": _confidence(item),
        "reading_order": reading_order,
        "parent_id": None,
        "children": [],
        "table_cells": [],
        "metadata": metadata,
    }


def _block_text(item: dict[str, Any], item_type: str) -> str:
    if item_type == "table":
        return _joined_text(item.get("table_caption") or item.get("text"))
    if item_type in {"equation", "formula", "interline_equation"}:
        return _formula_value(item) or ""
    if item_type == "code":
        return str(item.get("code_body") or item.get("text") or "")
    if item_type == "list":
        return _joined_text(item.get("list_items") or item.get("text"))
    return _joined_text(item.get("text") or item.get("image_caption") or item.get("img_caption"))


def _formula_value(item: dict[str, Any]) -> str | None:
    return _optional_string(item.get("latex") or item.get("text"))


def _confidence(item: dict[str, Any]) -> float | None:
    value = item.get("score")
    if not isinstance(value, (int, float)):
        return None
    return float(value) if 0 <= value <= 1 else None


def _polygon(value: Any) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
        x1, y1, x2, y2 = (max(0.0, float(item)) for item in value)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    points = [
        [max(0.0, float(point[0])), max(0.0, float(point[1]))]
        for point in value
        if isinstance(point, (list, tuple))
        and len(point) >= 2
        and isinstance(point[0], (int, float))
        and isinstance(point[1], (int, float))
    ]
    return points if len(points) >= 3 else []


def _non_negative_int(value: Any, fallback: int) -> int:
    return max(0, int(value)) if isinstance(value, (int, float)) else fallback


def _optional_string(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def _joined_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value if item not in (None, ""))
    return str(value or "")


__all__ = ["CONTENT_LIST_COORDINATE_SIZE", "normalize_content_list"]