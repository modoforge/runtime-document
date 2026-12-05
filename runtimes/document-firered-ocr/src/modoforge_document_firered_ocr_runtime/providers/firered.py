"""Official FireRed-OCR Transformers adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modoforge_document_firered_ocr_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_document_firered_ocr_runtime.input import render_pages
from modoforge_document_firered_ocr_runtime.manifest import (
    DEFAULT_CAPABILITIES,
    MODEL_REPOSITORY,
)
from modoforge_document_firered_ocr_runtime.prompt import generate_conversation
from modoforge_document_firered_ocr_runtime.providers.base import DocumentAnalysisRuntimeProvider
from modoforge_document_firered_ocr_runtime.providers.normalize import normalize_document
from modoforge_document_firered_ocr_runtime.runtime import RUNTIME


class FireRedOCRRuntimeProvider(DocumentAnalysisRuntimeProvider):
    name = "firered-ocr"

    def __init__(self) -> None:
        self._model: Any | None = None
        self._processor: Any | None = None

    def analyze(
        self, *, input_path: Path, output_dir: Path, model: str,
        device: str, caps: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        _validate_caps(caps)
        del device
        try:
            artifact_dir = output_dir / self.name / input_path.stem
            artifact_dir.mkdir(parents=True, exist_ok=True)
            pages = render_pages(input_path, artifact_dir)
            if not pages:
                raise ProviderExecutionError(
                    "FireRed-OCR received an empty document", reason="firered_document_empty"
                )
            model_instance, processor = self._engine()
            page_outputs = [
                _infer_page(model_instance, processor, page.path) for page in pages
            ]
            return normalize_document(
                page_outputs, pages, source_path=input_path,
                model=model, artifact_dir=artifact_dir,
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"FireRed-OCR analysis failed: {exc}", reason="firered_analysis_failed"
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import torch
            import transformers
            from transformers import Qwen3VLForConditionalGeneration
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        del Qwen3VLForConditionalGeneration
        if not torch.cuda.is_available():
            return False, "CUDA is not available"
        return True, f"transformers={transformers.__version__}, torch={torch.__version__}"

    def download_model(self, *, model: str, device: str) -> None:
        del model, device
        try:
            from huggingface_hub import snapshot_download
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "huggingface-hub is required to download FireRed-OCR",
                reason="firered_download_dependency_missing",
            ) from exc
        snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision="main",
            local_dir=RUNTIME.models_root / "FireRed-OCR-2B",
        )

    def _engine(self):
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "PyTorch and Transformers with Qwen3-VL support are required",
                reason="firered_transformers_dependency_missing",
            ) from exc
        local_model = RUNTIME.models_root / "FireRed-OCR-2B"
        model_path = str(local_model) if (local_model / "config.json").is_file() else MODEL_REPOSITORY
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._processor = AutoProcessor.from_pretrained(model_path)
        return self._model, self._processor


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


def _infer_page(model: Any, processor: Any, image_path: Path) -> str:
    inputs = processor.apply_chat_template(
        generate_conversation(image_path),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=8192)
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids, strict=True)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return str(output_text[0])


__all__ = ["FireRedOCRRuntimeProvider"]