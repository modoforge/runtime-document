"""RapidOCR 3.10 runtime adapter using ONNX Runtime CPU."""

from __future__ import annotations

import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

from modoforge_runtime_common.errors import MissingDependencyError, ProviderExecutionError
from modoforge_runtime_common.video import (
    VideoStreamNotFoundError,
    process_video_targets,
    region_pixels,
)
from modoforge_runtime_common.video_text import VideoTextAppearanceGate

from modoforge_ocr_rapidocr_runtime.model_assets import (
    V5_RECOGNIZERS,
    ensure_components,
    models_directory,
    pipeline_components,
)
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME


log = logging.getLogger(__name__)


class RapidOCRRuntimeProvider:
    name = "rapidocr"

    def recognize(
        self,
        *,
        input_path: Path,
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
            from PIL import Image
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "RapidOCR runtime dependencies are not installed",
                reason="rapidocr_dependency_missing",
            ) from exc
        try:
            with Image.open(input_path) as image:
                width, height = image.size
            engine = _engine(
                model,
                use_textline_orientation=use_textline_orientation,
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_thresh=text_det_thresh,
            )
            result = engine(str(input_path), **_call_options(
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
                text_rec_score_thresh=text_rec_score_thresh,
                return_word_box=return_word_box,
            ))
            return _normalize_result(
                result,
                width=width,
                height=height,
                model=model,
                input_path=input_path,
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"RapidOCR recognition failed: {exc}",
                reason="rapidocr_recognition_failed",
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
                "RapidOCR video dependencies are not installed",
                reason="rapidocr_dependency_missing",
            ) from exc
        try:
            engine = _engine(
                model,
                use_textline_orientation=use_textline_orientation,
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_thresh=text_det_thresh,
            )
            call_options = _call_options(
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
                            engine,
                            image=image,
                            regions=regions,
                            model=model,
                            input_path=input_path,
                            call_options=call_options,
                        ),
                },
            )
            return {"frames": frames}
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except VideoStreamNotFoundError as exc:
            raise ProviderExecutionError(str(exc), reason="video_stream_missing") from exc
        except Exception as exc:
            raise ProviderExecutionError(
                f"RapidOCR video recognition failed: {exc}",
                reason="rapidocr_video_recognition_failed",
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
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "RapidOCR video detection dependencies are not installed",
                reason="rapidocr_dependency_missing",
            ) from exc
        try:
            engine = _engine(
                model,
                roles=("det",),
                text_det_limit_side_len=text_det_limit_side_len,
                text_det_thresh=text_det_thresh,
            )
            call_options = _detection_call_options(
                text_det_box_thresh=text_det_box_thresh,
                text_det_unclip_ratio=text_det_unclip_ratio,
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
                    detect_region=lambda crop: _detect_region(
                        engine,
                        image=crop,
                        call_options=call_options,
                    ),
                ),
            )
            return {"frames": frames}
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except VideoStreamNotFoundError as exc:
            raise ProviderExecutionError(str(exc), reason="video_stream_missing") from exc
        except Exception as exc:
            raise ProviderExecutionError(
                f"RapidOCR video text detection failed: {exc}",
                reason="rapidocr_video_detection_failed",
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import onnxruntime
            import rapidocr  # noqa: F401
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        return True, f"rapidocr={version('rapidocr')}, onnxruntime={onnxruntime.__version__}"

    def download_model(self, *, model: str) -> None:
        ensure_components(RUNTIME.models_root, pipeline_components(model).values())


def _engine(
    model: str,
    *,
    roles: tuple[str, ...] | None = None,
    use_textline_orientation: bool | None = None,
    text_det_limit_side_len: int | None = None,
    text_det_thresh: float | None = None,
) -> Any:
    try:
        from rapidocr import RapidOCR
    except (ImportError, ModuleNotFoundError) as exc:
        raise MissingDependencyError(
            "RapidOCR runtime dependencies are not installed",
            reason="rapidocr_dependency_missing",
        ) from exc
    if roles is None:
        if use_textline_orientation is None and model in V5_RECOGNIZERS:
            log.warning(
                "Text-line orientation is off by default for %s because it can flip upright lines. "
                "Pass --use-textline-orientation to correct upside-down lines, "
                "or --no-use-textline-orientation to explicitly keep it off.",
                model,
            )
            use_textline_orientation = False
        roles = ("det", "rec") if use_textline_orientation is False else ("det", "cls", "rec")
    components = pipeline_components(model)
    paths = ensure_components(RUNTIME.models_root, (components[role] for role in roles))
    return RapidOCR(params=_engine_params(
        model_paths={role: paths[components[role]] for role in roles},
        use_textline_orientation=use_textline_orientation,
        text_det_limit_side_len=text_det_limit_side_len,
        text_det_thresh=text_det_thresh,
    ))


def _engine_params(
    *,
    model_paths: dict[str, Path],
    use_textline_orientation: bool | None,
    text_det_limit_side_len: int | None,
    text_det_thresh: float | None,
) -> dict[str, Any]:
    sections = {"det": "Det", "cls": "Cls", "rec": "Rec"}
    options = {
        # Keep any upstream fallback download out of the installed package directory.
        "Global.model_root_dir": str(models_directory(RUNTIME.models_root)),
        "Global.use_cls": use_textline_orientation,
        **{f"{sections[role]}.model_path": str(path) for role, path in model_paths.items()},
        "Det.limit_side_len": text_det_limit_side_len,
        "Det.thresh": text_det_thresh,
    }
    return {key: value for key, value in options.items() if value is not None}


def _detection_call_options(
    *,
    text_det_box_thresh: float | None,
    text_det_unclip_ratio: float | None,
) -> dict[str, Any]:
    options = {
        "box_thresh": text_det_box_thresh,
        "unclip_ratio": text_det_unclip_ratio,
    }
    return {key: value for key, value in options.items() if value is not None}


def _call_options(
    *,
    text_det_box_thresh: float | None,
    text_det_unclip_ratio: float | None,
    text_rec_score_thresh: float | None,
    return_word_box: bool | None,
) -> dict[str, Any]:
    options = {
        "box_thresh": text_det_box_thresh,
        "unclip_ratio": text_det_unclip_ratio,
        "text_score": text_rec_score_thresh,
        "return_word_box": return_word_box,
    }
    return {key: value for key, value in options.items() if value is not None}


def _normalize_result(
    result: Any,
    *,
    width: int,
    height: int,
    model: str,
    input_path: Path,
) -> dict[str, Any]:
    boxes = result.boxes if result.boxes is not None else []
    texts = result.txts if result.txts is not None else []
    scores = result.scores if result.scores is not None else []
    word_results = getattr(result, "word_results", ()) or ()
    lines: list[dict[str, Any]] = []
    for index, text in enumerate(texts):
        if index >= len(boxes):
            continue
        confidence = float(scores[index]) if index < len(scores) else None
        words = []
        if index < len(word_results) and word_results[index]:
            words = [
                {
                    "text": str(word),
                    "polygon": _four_point_polygon(box),
                    "confidence": float(score) if score is not None else None,
                }
                for word, score, box in word_results[index]
                if box is not None
            ]
        lines.append({
            "text": str(text),
            "polygon": _four_point_polygon(boxes[index]),
            "confidence": confidence,
            "words": words,
        })
    return {
        "text": "\n".join(line["text"] for line in lines),
        "image_width": width,
        "image_height": height,
        "lines": lines,
        "provider": "rapidocr",
        "model": model,
        "orientation": None,
        "input": str(input_path),
        "raw": {
            "boxes": _json_value(boxes),
            "txts": _json_value(texts),
            "scores": _json_value(scores),
            "word_results": _json_value(word_results),
        },
    }


def _recognize_video_frame(
    engine: Any,
    *,
    image: Any,
    regions: list[dict[str, Any]],
    model: str,
    input_path: Path,
    call_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    height, width = image.shape[:2]
    selected_regions = regions or [{"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}]
    lines: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    for region in selected_regions:
        left, top, right, bottom = region_pixels(region, width=width, height=height)
        result = engine(image[top:bottom, left:right], **(call_options or {}))
        normalized = _normalize_result(
            result,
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
        raw_results.append(normalized["raw"])
    return {
        "text": "\n".join(line["text"] for line in lines),
        "image_width": width,
        "image_height": height,
        "lines": lines,
        "provider": "rapidocr",
        "model": model,
        "orientation": None,
        "input": str(input_path),
        "raw": {"regions": raw_results},
    }


def _detect_region(
    engine: Any,
    *,
    image: Any,
    call_options: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    result = engine(
        image,
        **(call_options or {}),
        use_det=True,
        use_cls=False,
        use_rec=False,
    )
    boxes = result.boxes if result.boxes is not None else []
    scores = result.scores if result.scores is not None else []
    for index, box in enumerate(boxes):
        detections.append({
            "polygon": _four_point_polygon(box),
            "confidence": float(scores[index]) if index < len(scores) else None,
        })
    return detections


def _four_point_polygon(value: Any) -> list[list[float]]:
    points = [[float(point[0]), float(point[1])] for point in value]
    if len(points) != 4:
        raise ProviderExecutionError(
            "RapidOCR returned invalid text geometry",
            reason="rapidocr_result_invalid",
        )
    return points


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


__all__ = ["RapidOCRRuntimeProvider"]