"""Recognize text in selected video frames without image intermediates."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from modoforge_ocr_paddleocr_runtime.commands.inference import run_inference
from modoforge_ocr_paddleocr_runtime.providers import OCR_PROVIDER
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "recognize-video")


def run(args: argparse.Namespace) -> int:
    return run_video(args, OCR_PROVIDER.recognize_video)


def run_video(args: argparse.Namespace, method: Callable[..., dict[str, Any]]) -> int:
    RUNTIME.resolve_provider(kind=None, provider=args.provider)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input video does not exist: {input_path}", reason="input_missing"
        )
    if args.source_stream_index < 0:
        raise InvalidArgumentError(
            "source stream index must be non-negative",
            reason="source_stream_index_invalid",
        )
    payload = run_inference(args, method, input_path, **_read_request())
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


def _read_request() -> dict[str, Any]:
    try:
        payload = json.loads(sys.stdin.read())
    except json.JSONDecodeError as exc:
        raise InvalidArgumentError(
            f"video OCR request is invalid JSON: {exc}", reason="request_invalid"
        ) from exc
    if not isinstance(payload, dict):
        raise InvalidArgumentError(
            "video OCR request must be an object", reason="request_invalid"
        )
    time_base = str(payload.get("time_base") or "")
    try:
        if Fraction(time_base) <= 0:
            raise ValueError
    except (ValueError, ZeroDivisionError) as exc:
        raise InvalidArgumentError(
            "video OCR time_base must be a positive fraction",
            reason="time_base_invalid",
        ) from exc
    targets = payload.get("targets")
    if not isinstance(targets, list) or not targets:
        raise InvalidArgumentError(
            "video OCR targets must be a non-empty array", reason="targets_invalid"
        )
    normalized_targets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for target in targets:
        if not isinstance(target, dict):
            raise InvalidArgumentError(
                "video OCR target must be an object", reason="targets_invalid"
            )
        target_id = str(target.get("id") or "").strip()
        pts = target.get("pts")
        if not target_id or target_id in seen_ids or not isinstance(pts, int):
            raise InvalidArgumentError(
                "video OCR targets require unique ids and integer PTS values",
                reason="targets_invalid",
            )
        seen_ids.add(target_id)
        normalized_targets.append({"id": target_id, "pts": pts})
    regions = payload.get("regions") or []
    if not isinstance(regions, list):
        raise InvalidArgumentError(
            "video OCR regions must be an array", reason="regions_invalid"
        )
    for region in regions:
        if not _valid_region(region):
            raise InvalidArgumentError(
                "video OCR regions must use normalized in-frame rectangles",
                reason="regions_invalid",
            )
    force_detection = payload.get("force_detection", False)
    if not isinstance(force_detection, bool):
        raise InvalidArgumentError(
            "video OCR force_detection must be boolean",
            reason="force_detection_invalid",
        )
    return {
        "time_base": time_base,
        "targets": normalized_targets,
        "regions": regions,
        "force_detection": force_detection,
    }


def _valid_region(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    try:
        x = float(value["x"])
        y = float(value["y"])
        width = float(value["width"])
        height = float(value["height"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        0.0 <= x < 1.0
        and 0.0 <= y < 1.0
        and width > 0.0
        and height > 0.0
        and x + width <= 1.0
        and y + height <= 1.0
    )


__all__ = ["add_arguments", "run"]