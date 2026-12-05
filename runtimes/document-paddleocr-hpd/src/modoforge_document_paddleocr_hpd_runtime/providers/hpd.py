"""Official HPD-Parsing vLLM adapter."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from modoforge_document_paddleocr_hpd_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_document_paddleocr_hpd_runtime.input import render_pages
from modoforge_document_paddleocr_hpd_runtime.manifest import (
    DEFAULT_CAPABILITIES,
    MODEL_REPOSITORY,
)
from modoforge_document_paddleocr_hpd_runtime.providers.base import (
    DocumentAnalysisRuntimeProvider,
)
from modoforge_document_paddleocr_hpd_runtime.providers.normalize import normalize_document
from modoforge_document_paddleocr_hpd_runtime.runtime import RUNTIME


_PROMPT = "document parsing with fork."


class HPDParsingRuntimeProvider(DocumentAnalysisRuntimeProvider):
    name = "paddleocr-hpd"

    def __init__(self) -> None:
        self._llm: Any | None = None
        self._sampling_params: Any | None = None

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
        del device
        try:
            artifact_dir = output_dir / self.name / input_path.stem
            artifact_dir.mkdir(parents=True, exist_ok=True)
            pages = render_pages(input_path, artifact_dir)
            if not pages:
                raise ProviderExecutionError(
                    "HPD-Parsing received an empty document",
                    reason="hpd_document_empty",
                )
            llm, sampling_params = self._engine()
            conversations = [_conversation(page.path) for page in pages]
            outputs = llm.chat(messages=conversations, sampling_params=sampling_params)
            page_outputs = [str(output.outputs[0].text) for output in outputs]
            return normalize_document(
                page_outputs,
                pages,
                source_path=input_path,
                model=model,
                artifact_dir=artifact_dir,
            )
        except (MissingDependencyError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                f"HPD-Parsing analysis failed: {exc}",
                reason="hpd_analysis_failed",
            ) from exc

    def health_check(self) -> tuple[bool, str]:
        try:
            import torch
            import vllm
        except (ImportError, OSError) as exc:
            return False, f"{exc.__class__.__name__}: {exc}"
        if not torch.cuda.is_available():
            return False, "CUDA is not available"
        return True, f"vllm={vllm.__version__}, torch={torch.__version__}"

    def download_model(self, *, model: str, device: str) -> None:
        del model, device
        try:
            from huggingface_hub import snapshot_download
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "huggingface-hub is required to download HPD-Parsing",
                reason="hpd_download_dependency_missing",
            ) from exc
        snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision="main",
            local_dir=RUNTIME.models_root / "HPD-Parsing",
        )

    def _engine(self):
        if self._llm is not None and self._sampling_params is not None:
            return self._llm, self._sampling_params
        try:
            from vllm import LLM, SamplingParams
        except (ImportError, ModuleNotFoundError) as exc:
            raise MissingDependencyError(
                "the official customized HPD-Parsing vLLM build is not installed",
                reason="hpd_vllm_dependency_missing",
            ) from exc
        local_model = RUNTIME.models_root / "HPD-Parsing"
        if (local_model / "config.json").is_file() and (local_model / "P-MTP" / "config.json").is_file():
            model_path = str(local_model)
            mtp_path = str(local_model / "P-MTP")
        else:
            model_path = MODEL_REPOSITORY
            mtp_path = f"{MODEL_REPOSITORY}/P-MTP"
        self._llm = LLM(
            model=model_path,
            trust_remote_code=True,
            max_model_len=16384,
            limit_mm_per_prompt={"image": 1},
            gpu_memory_utilization=0.9,
            attention_backend="FLASHINFER",
            enable_prefix_caching=True,
            speculative_config={
                "method": "medusa",
                "model": mtp_path,
                "num_speculative_tokens": 6,
            },
        )
        self._sampling_params = SamplingParams(temperature=0, max_tokens=8000)
        return self._llm, self._sampling_params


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


def _conversation(image_path: Path) -> list[dict[str, Any]]:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            {"type": "text", "text": _PROMPT},
        ],
    }]


__all__ = ["HPDParsingRuntimeProvider"]