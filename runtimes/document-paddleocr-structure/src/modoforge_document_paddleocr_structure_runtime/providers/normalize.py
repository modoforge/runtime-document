from __future__ import annotations

from pathlib import Path
from typing import Any


_FORMULA_LABELS = {"formula", "interline_equation", "equation"}


def normalize_pages(
    page_payloads: list[dict[str, Any]],
    *,
    provider: str,
    model: str,
    source_path: Path,
    markdown_pages: list[str] | None = None,
    artifacts: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    markdown_pages = markdown_pages or []
    pages = [
        _normalize_page(payload, fallback_index=index, markdown=_item(markdown_pages, index, ""))
        for index, payload in enumerate(page_payloads)
    ]
    text = "\n\n".join(
        block["text"]
        for page in pages
        for block in page["blocks"]
        if block.get("text")
    )
    markdown = "\n\n".join(page for page in markdown_pages if page)
    html = "\n".join(
        block["html"]
        for page in pages
        for block in page["blocks"]
        if block["type"] == "table" and block.get("html")
    )
    return {
        "provider": provider,
        "model": model,
        "source_path": str(source_path),
        "pages": pages,
        "text": text,
        "markdown": markdown,
        "html": html,
        "artifacts": artifacts or [],
        "warnings": [],
        "raw": {"pages": page_payloads},
    }


def _normalize_page(
    payload: dict[str, Any],
    *,
    fallback_index: int,
    markdown: str,
) -> dict[str, Any]:
    result = payload.get("res", payload)
    page_index = _integer(result.get("page_index"), fallback_index)
    page_id = f"page-{page_index}"
    parsing_blocks = result.get("parsing_res_list") or []
    blocks = [
        _normalize_block(block, page_id=page_id, fallback_order=index)
        for index, block in enumerate(parsing_blocks)
    ]
    table_indexes = [index for index, block in enumerate(blocks) if block["type"] == "table"]
    formula_indexes = [
        index for index, block in enumerate(blocks) if block["type"] in _FORMULA_LABELS
    ]
    for index, table in enumerate(result.get("table_res_list") or []):
        if index < len(table_indexes):
            _apply_table(blocks[table_indexes[index]], table)
    for index, formula in enumerate(result.get("formula_res_list") or []):
        if index < len(formula_indexes):
            _apply_formula(blocks[formula_indexes[index]], formula)
    return {
        "index": page_index,
        "width": _optional_float(result.get("width")),
        "height": _optional_float(result.get("height")),
        "unit": "pixel",
        "orientation": _orientation(result),
        "blocks": blocks,
        "raw": result,
    }


def _normalize_block(
    block: dict[str, Any],
    *,
    page_id: str,
    fallback_order: int,
) -> dict[str, Any]:
    block_index = _integer(block.get("block_id"), fallback_order)
    reading_order = _integer(block.get("block_order"), fallback_order)
    return {
        "id": f"{page_id}-block-{block_index}",
        "type": str(block.get("block_label") or "unknown"),
        "page_index": int(page_id.removeprefix("page-")),
        "text": str(block.get("block_content") or ""),
        "markdown": None,
        "html": None,
        "latex": None,
        "reading_order": reading_order,
        "confidence": None,
        "polygon": _polygon(block.get("block_bbox")) or None,
        "parent_id": None,
        "children": [],
        "table_cells": [],
        "metadata": {},
    }


def _apply_table(block: dict[str, Any], table: dict[str, Any]) -> None:
    block["html"] = str(table.get("pred_html") or "") or None
    block["metadata"] = {
        **block["metadata"],
        "cell_boxes": table.get("cell_box_list") or [],
        "table_ocr_pred": table.get("table_ocr_pred"),
    }


def _apply_formula(block: dict[str, Any], formula: dict[str, Any]) -> None:
    polygon = _polygon(formula.get("rec_polys"))
    block["latex"] = str(formula.get("rec_formula") or "") or None
    if polygon:
        block["polygon"] = polygon
    block["metadata"] = {
        **block["metadata"],
        "formula_region_id": formula.get("formula_region_id"),
    }


def _polygon(value: Any) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    if len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
        x1, y1, x2, y2 = (float(item) for item in value)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    points: list[list[float]] = []
    for point in value:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            points.append([float(point[0]), float(point[1])])
    return points


def _integer(value: Any, fallback: int) -> int:
    return int(value) if isinstance(value, (int, float)) else fallback


def _optional_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _orientation(result: dict[str, Any]) -> int | None:
    angle = (result.get("doc_preprocessor_res") or {}).get("angle")
    return int(angle) if angle in (0, 90, 180, 270) else None


def _item(items: list[Any], index: int, fallback: Any = None) -> Any:
    return items[index] if index < len(items) else fallback
