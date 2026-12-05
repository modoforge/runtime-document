"""PaddleOCR 3.x runtime adapter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import MissingDependencyError, ProviderExecutionError
from modoforge_runtime_common.video import (
    VideoStreamNotFoundError,
    process_video_targets,
    region_pixels,
)
from modoforge_runtime_common.video_text import VideoTextAppearanceGate

from modoforge_ocr_paddleocr_runtime.manifest import V5_RECOGNIZERS
from modoforge_ocr_paddleocr_runtime.model_assets import (
    ensure_components,
    models_directory,
    pipeline_models,
)
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME


log = logging.getLogger(__name__)


class PaddleOCRRuntimeProvider:
    name = "paddleocr"

    def recognize(
        self,
        *,
        input_path: Path,
        model: str,
        device: str,
        use_doc_orientation_classify: bool | None = None,
        use_doc_unwarping: bool | None = None,
        use_textline_orientation: bool | None = None,
        text_det_limit_side_len: int | None = None,
        text_det_thresh: float | None = None,
        text_det_box_thresh: float | None = None,
        text_det_unclip_ratio: float | None = None,
        text_rec_score_thresh: float | None = None,
        return_word_box: bool | None = None,
    ) -> dict[str, Any]:
        try:
            from PIL import Image
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PaddleOCR runtime dependencies are not installed",
                reason="paddleocr_dependency_missing",
            ) from exc
        try:
            with Image.open(input_path) as image:
                width, height = image.size
            pipeline = _pipeline(model, device)
            predict_options = _predict_options(
                use_doc_orientation_classify=use_doc_orientation_classify,
                use_doc_unwarping=use_doc_unwarping,
                use_textline_orientation=_resolve_textline_orientation(
                    model, use_textline_orientation
                ),
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_thresh=text_det_thresh,
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                return_word_box=return_word_box,
            )
            results = list(pipeline.predict(str(input_path), **predict_options))
            pages = [_result_json(result) for result in results]
            return _normalize_result(
                pages,
                width=width,
                height=height,
                model=model,
                input_path=input_path,
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"PaddleOCR recognition failed: {exc}",
                reason="paddleocr_recognition_failed",
            ) from exc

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
        use_textline_orientation: bool | None = None,
        text_det_limit_side_len: int | None = None,
        text_det_thresh: float | None = None,
        text_det_box_thresh: float | None = None,
        text_det_unclip_ratio: float | None = None,
        text_rec_score_thresh: float | None = None,
        return_word_box: bool | None = None,
    ) -> dict[str, Any]:
        try:
            import av  # noqa: F401
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PaddleOCR video dependencies are not installed",
                reason="paddleocr_dependency_missing",
            ) from exc
        try:
            pipeline = _pipeline(model, device)
            predict_options = _predict_options(
                use_textline_orientation=_resolve_textline_orientation(
                    model, use_textline_orientation
                ),
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_thresh=text_det_thresh,
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                return_word_box=return_word_box,
            )
            frames = process_video_targets(
                input_path=input_path,
                source_stream_index=source_stream_index,
                time_base=time_base,
                targets=targets,
                process_frame=lambda image, _actual_pts: {
                    "result": _recognize_video_frame(
                        pipeline,
                        image=image,
                        regions=regions,
                        model=model,
                        input_path=input_path,
                        predict_options=predict_options,
                    )
                },
            )
            return {"frames": frames}
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except VideoStreamNotFoundError as exc:
            raise ProviderExecutionError(str(exc), reason="video_stream_missing") from exc
        except Exception as exc:
            raise ProviderExecutionError(
                f"PaddleOCR video recognition failed: {exc}",
                reason="paddleocr_video_recognition_failed",
            ) from exc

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
        text_det_limit_side_len: int | None = None,
        text_det_thresh: float | None = None,
        text_det_box_thresh: float | None = None,
        text_det_unclip_ratio: float | None = None,
        force_detection: bool = False,
    ) -> dict[str, Any]:
        try:
            import av  # noqa: F401
            from paddleocr import TextDetection
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PaddleOCR video detection dependencies are not installed",
                reason="paddleocr_dependency_missing",
            ) from exc
        try:
            detector_options = {
                "limit_side_len": text_det_limit_side_len,
                "thresh": text_det_thresh,
                "box_thresh": text_det_box_thresh,
                "unclip_ratio": text_det_unclip_ratio,
            }
            detector_name = pipeline_models(model)["text_detection_model_name"]
            ensure_components(models_directory(RUNTIME.models_root), (detector_name,))
            detector = TextDetection(
                model_name=detector_name,
                device=device,
                **{key: value for key, value in detector_options.items() if value is not None},
            )
            gate = VideoTextAppearanceGate(force_detection=force_detection)
            frames = process_video_targets(
                input_path=input_path,
                source_stream_index=source_stream_index,
                time_base=time_base,
                targets=targets,
                process_frame=lambda image, actual_pts: gate.analyze(
                    image,
                    regions=regions,
                    actual_pts=actual_pts,
                    time_base=time_base,
                    detect_region=lambda crop: _detect_region(detector, image=crop),
                ),
            )
            return {"frames": frames}
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except VideoStreamNotFoundError as exc:
            raise ProviderExecutionError(str(exc), reason="video_stream_missing") from exc
        except Exception as exc:
            raise ProviderExecutionError(
                f"PaddleOCR video text detection failed: {exc}",
                reason="paddleocr_video_detection_failed",
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import paddle
            import paddleocr
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        return True, f"paddle={paddle.__version__}, paddleocr={paddleocr.__version__}"

    def download_model(self, *, model: str, device: str) -> None:
        _pipeline(model, device)


def _pipeline(model: str, device: str):
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise MissingDependencyError(
            "PaddleOCR runtime dependencies are not installed", reason="paddleocr_dependency_missing"
        ) from exc
    models = pipeline_models(model)
    ensure_components(models_directory(RUNTIME.models_root), models.values())
    return PaddleOCR(device=device, **models)


def _predict_options(**options: Any) -> dict[str, Any]:
    return {key: value for key, value in options.items() if value is not None}


def _resolve_textline_orientation(model: str, requested: bool | None) -> bool | None:
    if requested is None and model in V5_RECOGNIZERS:
        log.warning(
            "Text-line orientation is off by default for %s because it can flip upright lines. "
            "Pass --use-textline-orientation to correct upside-down lines, "
            "or --no-use-textline-orientation to explicitly keep it off.",
            model,
        )
        return False
    return requested


def _result_json(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if not isinstance(payload, dict):
        raise ProviderExecutionError(
            "PaddleOCR returned an unsupported result payload",
            reason="paddleocr_result_invalid",
        )
    return _json_value(payload)


def _normalize_result(
    pages: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    model: str,
    input_path: Path,
) -> dict[str, Any]:
    lines: list[dict[str, Any]] = []
    orientation: int | None = None
    for page in pages:
        result = page.get("res", page)
        texts = result.get("rec_texts") or result.get("texts") or []
        scores = result.get("rec_scores") or result.get("scores") or []
        polygons = result.get("rec_polys") or result.get("dt_polys") or result.get("polys") or []
        word_texts = result.get("text_word") or []
        word_boxes = result.get("text_word_boxes") or []
        angle = result.get("doc_preprocessor_res", {}).get("angle")
        if angle in (0, 90, 180, 270):
            orientation = angle
        for index, text in enumerate(texts):
            if index >= len(polygons):
                continue
            polygon = _four_point_polygon(polygons[index])
            confidence = float(scores[index]) if index < len(scores) else None
            words = []
            if index < len(word_texts) and index < len(word_boxes):
                words = [
                    {
                        "text": str(word),
                        "polygon": _four_point_polygon(box),
                        "confidence": None,
                    }
                    for word, box in zip(word_texts[index], word_boxes[index])
                ]
            lines.append({"text": str(text), "polygon": polygon, "confidence": confidence, "words": words})
    return {
        "text": "\n".join(line["text"] for line in lines),
        "image_width": width,
        "image_height": height,
        "lines": lines,
        "provider": "paddleocr",
        "model": model,
        "orientation": orientation,
        "input": str(input_path),
        "raw": {"pages": pages},
    }


def _recognize_video_frame(
    pipeline: Any,
    *,
    image: Any,
    regions: list[dict[str, Any]],
    model: str,
    input_path: Path,
    predict_options: dict[str, Any],
) -> dict[str, Any]:
    height, width = image.shape[:2]
    selected_regions = regions or [{"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}]
    lines: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    orientation: int | None = None
    for region in selected_regions:
        left, top, right, bottom = region_pixels(region, width=width, height=height)
        crop = image[top:bottom, left:right]
        region_pages = [
            _result_json(result)
            for result in pipeline.predict(crop, **predict_options)
        ]
        normalized = _normalize_result(
            region_pages,
            width=right - left,
            height=bottom - top,
            model=model,
            input_path=input_path,
        )
        for line in normalized["lines"]:
            shifted = dict(line)
            shifted["polygon"] = [
                [point[0] + left, point[1] + top]
                for point in line["polygon"]
            ]
            shifted["words"] = [
                {
                    **word,
                    "polygon": [
                        [point[0] + left, point[1] + top]
                        for point in word["polygon"]
                    ],
                }
                for word in line["words"]
            ]
            lines.append(shifted)
        pages.extend(normalized["raw"]["pages"])
        if orientation is None:
            orientation = normalized["orientation"]
    return {
        "text": "\n".join(line["text"] for line in lines),
        "image_width": width,
        "image_height": height,
        "lines": lines,
        "provider": "paddleocr",
        "model": model,
        "orientation": orientation,
        "input": str(input_path),
        "raw": {"pages": pages},
    }


def _detect_region(
    detector: Any,
    *,
    image: Any,
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for prediction in detector.predict(image):
        payload = _result_json(prediction)
        result = payload.get("res", payload)
        polygons = result.get("dt_polys") or result.get("polys") or []
        scores = result.get("dt_scores") or result.get("scores") or []
        for index, polygon in enumerate(polygons):
            detections.append({
                "polygon": _four_point_polygon(polygon),
                "confidence": float(scores[index]) if index < len(scores) else None,
            })
    return detections


def _four_point_polygon(value: Any) -> list[list[float]]:
    if len(value) == 4 and all(isinstance(coordinate, (int, float)) for coordinate in value):
        left, top, right, bottom = (float(coordinate) for coordinate in value)
        return [[left, top], [right, top], [right, bottom], [left, bottom]]
    points = [[float(point[0]), float(point[1])] for point in value]
    if len(points) == 4:
        return points
    if len(points) < 2:
        raise ProviderExecutionError(
            "PaddleOCR returned invalid text geometry",
            reason="paddleocr_result_invalid",
        )
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    return value


__all__ = ["PaddleOCRRuntimeProvider"]