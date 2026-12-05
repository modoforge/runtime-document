"""Official PP-StructureV3 pipeline adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_document_paddleocr_structure_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_document_paddleocr_structure_runtime.model_selection import (
    resolve_language,
    resolve_ocr_model_names,
)
from modoforge_document_paddleocr_structure_runtime.providers.base import (
    DocumentAnalysisRuntimeProvider,
)
from modoforge_document_paddleocr_structure_runtime.providers.normalize import normalize_pages


_CAPABILITY_ARGUMENTS = {
    "tables": "use_table_recognition",
    "formulas": "use_formula_recognition",
    "charts": "use_chart_recognition",
    "seals": "use_seal_recognition",
}


class PaddleOCRStructureRuntimeProvider(DocumentAnalysisRuntimeProvider):
    name = "paddleocr-structure"

    def analyze(
        self,
        *,
        input_path: Path,
        output_dir: Path,
        model: str,
        device: str,
        languages: tuple[str, ...],
        caps: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        language = resolve_language(languages)
        text_detection_model, text_recognition_model = resolve_ocr_model_names(model)
        capability_options = _capability_options(caps)
        try:
            from paddleocr import PPStructureV3
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PP-StructureV3 dependencies are not installed",
                reason="paddleocr_structure_dependency_missing",
            ) from exc
        try:
            artifact_dir = output_dir / self.name / input_path.stem
            artifact_dir.mkdir(parents=True, exist_ok=True)
            pipeline = PPStructureV3(
                lang=language,
                device=device,
                text_detection_model_name=text_detection_model,
                text_recognition_model_name=text_recognition_model,
                **capability_options,
            )
            results = list(pipeline.predict(input=str(input_path), **capability_options))
            page_payloads = [_result_json(result) for result in results]
            markdown_data = [_markdown_value(result) for result in results]
            for result in results:
                result.save_to_json(save_path=artifact_dir)
                result.save_to_markdown(save_path=artifact_dir)
                result.save_to_html(save_path=artifact_dir)
            markdown_pages = [
                str(item.get("markdown_texts") or item.get("text") or "")
                for item in markdown_data
            ]
            if len(markdown_pages) > 1:
                document_markdown = pipeline.concatenate_markdown_pages(markdown_data)
                if not isinstance(document_markdown, str):
                    document_markdown = document_markdown["markdown_texts"]
                (artifact_dir / "document.md").write_text(document_markdown, encoding="utf-8")
                markdown_pages = [document_markdown]
            return normalize_pages(
                page_payloads,
                provider=self.name,
                model=model,
                source_path=input_path,
                markdown_pages=markdown_pages,
                artifacts=_artifacts(artifact_dir),
            )
        except (InvalidArgumentError, MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"PP-StructureV3 analysis failed: {exc}",
                reason="paddleocr_structure_analysis_failed",
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import paddle
            import paddleocr
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        return True, f"paddle={paddle.__version__}, paddleocr={paddleocr.__version__}"

    def download_model(self, *, model: str, device: str) -> None:
        try:
            from paddleocr import PPStructureV3
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PP-StructureV3 dependencies are not installed",
                reason="paddleocr_structure_dependency_missing",
            ) from exc
        text_detection_model, text_recognition_model = resolve_ocr_model_names(model)
        PPStructureV3(
            device=device,
            text_detection_model_name=text_detection_model,
            text_recognition_model_name=text_recognition_model,
        )


def _capability_options(caps: dict[str, bool] | None) -> dict[str, bool]:
    if caps is None:
        return {}
    if not isinstance(caps, dict):
        raise InvalidArgumentError(
            "caps must be a capability boolean mapping", reason="caps_invalid"
        )
    options: dict[str, bool] = {}
    for capability, enabled in caps.items():
        argument = _CAPABILITY_ARGUMENTS.get(capability)
        if argument is None:
            raise InvalidArgumentError(
                f"document capability cannot be controlled: {capability}",
                reason="capability_not_controllable",
            )
        if type(enabled) is not bool:
            raise InvalidArgumentError(
                f"document capability value must be boolean: {capability}",
                reason="capability_value_invalid",
            )
        options[argument] = enabled
    return options


def _result_json(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if not isinstance(payload, dict):
        raise ProviderExecutionError(
            "PP-StructureV3 returned an unsupported result payload",
            reason="paddleocr_structure_result_invalid",
        )
    return _json_value(payload)


def _markdown_value(result: Any) -> dict[str, Any]:
    payload = getattr(result, "markdown", {})
    if callable(payload):
        payload = payload()
    if not isinstance(payload, dict):
        return {}
    return payload


def _artifacts(root: Path) -> list[dict[str, str]]:
    media_types = {
        ".json": "application/json",
        ".md": "text/markdown",
        ".html": "text/html",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    return [
        {
            "kind": file_path.suffix.removeprefix(".") or "file",
            "path": str(file_path),
            "media_type": media_types.get(file_path.suffix.lower(), "application/octet-stream"),
        }
        for file_path in sorted(root.rglob("*"))
        if file_path.is_file()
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


__all__ = ["PaddleOCRStructureRuntimeProvider"]
