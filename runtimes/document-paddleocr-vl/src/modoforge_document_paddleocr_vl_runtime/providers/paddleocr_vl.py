"""Official full PaddleOCR-VL pipeline adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_document_paddleocr_vl_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_document_paddleocr_vl_runtime.manifest import DEFAULT_CAPABILITIES
from modoforge_document_paddleocr_vl_runtime.providers.base import (
    DocumentAnalysisRuntimeProvider,
)
from modoforge_document_paddleocr_vl_runtime.providers.normalize import normalize_document


class PaddleOCRVLRuntimeProvider(DocumentAnalysisRuntimeProvider):
    name = "paddleocr-vl"

    def analyze(
        self,
        *,
        input_path: Path,
        output_dir: Path,
        model: str,
        device: str,
        caps: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        _validate_caps(caps)
        capability_options = _capability_options(caps)
        pipeline_class = _pipeline_class()
        try:
            artifact_dir = output_dir / self.name / input_path.stem
            artifact_dir.mkdir(parents=True, exist_ok=True)
            pipeline = pipeline_class(
                pipeline_version=_pipeline_version(model), device=device, **capability_options
            )
            page_results = list(pipeline.predict(input=str(input_path), **capability_options))
            if not page_results:
                raise ProviderExecutionError(
                    "PaddleOCR-VL returned no pages",
                    reason="paddleocr_vl_result_empty",
                )
            page_payloads = [_result_json(result) for result in page_results]
            for result in page_results:
                _save_result(result, artifact_dir)
            document_results = (
                list(pipeline.restructure_pages(page_results))
                if len(page_results) > 1
                else page_results
            )
            if len(page_results) > 1:
                for result in document_results:
                    _save_result(result, artifact_dir)
            markdown = "\n\n".join(
                value for value in (_markdown_text(result) for result in document_results) if value
            )
            html = "\n".join(
                value for value in (_html_text(result) for result in document_results) if value
            )
            return normalize_document(
                page_payloads,
                provider=self.name,
                model=model,
                source_path=input_path,
                markdown=markdown,
                html=html,
                artifacts=_artifacts(artifact_dir),
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"PaddleOCR-VL analysis failed: {exc}",
                reason="paddleocr_vl_analysis_failed",
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import paddle
            import paddleocr
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        return True, f"paddle={paddle.__version__}, paddleocr={paddleocr.__version__}"

    def download_model(self, *, model: str, device: str) -> None:
        _pipeline_class()(pipeline_version=_pipeline_version(model), device=device)


def _validate_caps(caps: dict[str, bool] | None) -> None:
    if caps is None:
        return
    if not isinstance(caps, dict):
        raise InvalidArgumentError(
            "caps must be a capability boolean mapping", reason="caps_invalid"
        )
    for capability, enabled in caps.items():
        if capability not in DEFAULT_CAPABILITIES:
            raise InvalidArgumentError(
                f"document capability is not supported: {capability}",
                reason="capability_not_supported",
            )
        if type(enabled) is not bool:
            raise InvalidArgumentError(
                f"document capability value must be boolean: {capability}",
                reason="capability_value_invalid",
            )
        if not DEFAULT_CAPABILITIES[capability]["overridable"]:
            raise InvalidArgumentError(
                f"document capability cannot be controlled independently: {capability}",
                reason="capability_not_controllable",
            )


def _capability_options(caps: dict[str, bool] | None) -> dict[str, bool]:
    if not caps:
        return {}
    arguments = {
        "layout": "use_layout_detection",
        "charts": "use_chart_recognition",
        "seals": "use_seal_recognition",
    }
    return {arguments[capability]: enabled for capability, enabled in caps.items()}


def _pipeline_class():
    try:
        from paddleocr import PaddleOCRVL
    except (ImportError, ModuleNotFoundError) as exc:
        raise MissingDependencyError(
            "PaddleOCR-VL document parser dependencies are not installed",
            reason="paddleocr_vl_dependency_missing",
        ) from exc
    return PaddleOCRVL


def _pipeline_version(model: str) -> str:
    return {"PaddleOCR-VL-1.6": "v1.6"}[model]


def _result_json(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
        payload = payload["res"]
    if not isinstance(payload, dict):
        raise ProviderExecutionError(
            "PaddleOCR-VL returned an unsupported result payload",
            reason="paddleocr_vl_result_invalid",
        )
    return _json_value(payload)


def _markdown_text(result: Any) -> str:
    payload = getattr(result, "markdown", {})
    if callable(payload):
        payload = payload()
    if isinstance(payload, dict):
        return str(payload.get("markdown_texts") or payload.get("text") or "")
    return str(payload) if payload else ""


def _html_text(result: Any) -> str:
    payload = getattr(result, "html", {})
    if callable(payload):
        payload = payload()
    if isinstance(payload, dict):
        return "\n".join(str(value) for value in payload.values() if value)
    return str(payload) if payload else ""


def _save_result(result: Any, artifact_dir: Path) -> None:
    result.save_to_json(save_path=artifact_dir)
    result.save_to_markdown(save_path=artifact_dir)
    save_to_html = getattr(result, "save_to_html", None)
    if callable(save_to_html):
        save_to_html(save_path=artifact_dir)


def _artifacts(root: Path) -> list[dict[str, str]]:
    media_types = {
        ".json": "application/json",
        ".md": "text/markdown",
        ".html": "text/html",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    return [
        {
            "kind": path.suffix.removeprefix(".") or "file",
            "path": str(path),
            "media_type": media_types.get(path.suffix.lower(), "application/octet-stream"),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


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


__all__ = ["PaddleOCRVLRuntimeProvider"]