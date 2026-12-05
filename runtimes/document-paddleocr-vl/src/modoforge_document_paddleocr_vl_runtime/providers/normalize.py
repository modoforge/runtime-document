"""Normalize official PaddleOCR-VL result payloads to the public wire contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any


_FORMULA_LABELS = {"formula", "display_formula", "inline_formula", "equation"}


def normalize_document(
    page_payloads: list[dict[str, Any]],
    *,
    provider: str,
    model: str,
    source_path: Path,
    markdown: str,
    html: str,
    artifacts: list[dict[str, str]],
) -> dict[str, Any]:
    pages = [_normalize_page(payload, index) for index, payload in enumerate(page_payloads)]
    text = "\n\n".join(
        block["text"] for page in pages for block in page["blocks"] if block["text"]
    )
    return {
        "source_path": str(source_path),
        "pages": pages,
        "text": text,
        "provider": provider,
        "model": model,
        "markdown": markdown,
        "html": html,
        "artifacts": artifacts,
        "warnings": [],
        "raw": {"pages": page_payloads},
    }


def _normalize_page(payload: dict[str, Any], index: int) -> dict[str, Any]:
    result = payload.get("res", payload)
    page_index = int(result.get("page_index", index))
    blocks = [
        _normalize_block(block, page_index=page_index, fallback_order=order)
        for order, block in enumerate(result.get("parsing_res_list") or [])
    ]
    return {
        "index": page_index,
        "width": _dimension(result.get("width")),
        "height": _dimension(result.get("height")),
        "unit": "pixel",
        "orientation": _orientation(result),
        "blocks": blocks,
        "raw": result,
    }


def _normalize_block(
    block: dict[str, Any], *, page_index: int, fallback_order: int
) -> dict[str, Any]:
    label = str(block.get("block_label") or "unknown")
    content = str(block.get("block_content") or "")
    block_index = int(block.get("block_id", fallback_order))
    order_value = block.get("block_order")
    reading_order = int(order_value) if isinstance(order_value, (int, float)) else fallback_order
    block_type = "formula" if label in _FORMULA_LABELS else label
    return {
        "id": f"page-{page_index}-block-{block_index}",
        "type": block_type,
        "page_index": page_index,
        "polygon": _polygon(block.get("block_polygon_points") or block.get("block_bbox")) or None,
        "text": content,
        "markdown": content or None,
        "html": (content or None) if block_type == "table" else None,
        "latex": (content or None) if block_type == "formula" else None,
        "confidence": None,
        "reading_order": reading_order,
        "parent_id": None,
        "children": [],
        "table_cells": [],
        "metadata": {
            "group_id": block.get("group_id"),
            "global_block_id": block.get("global_block_id"),
            "global_group_id": block.get("global_group_id"),
        },
    }


def _polygon(value: Any) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
        x1, y1, x2, y2 = (float(item) for item in value)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return [
        [float(point[0]), float(point[1])]
        for point in value
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]


def _dimension(value: Any) -> float | None:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return float(value) if isinstance(value, (int, float)) else None


def _orientation(result: dict[str, Any]) -> int | None:
    preprocessor = result.get("doc_preprocessor_res") or {}
    if isinstance(preprocessor, list):
        preprocessor = preprocessor[0] if preprocessor else {}
    angle = preprocessor.get("angle") if isinstance(preprocessor, dict) else None
    return int(angle) if angle in (0, 90, 180, 270) else None


__all__ = ["normalize_document"]