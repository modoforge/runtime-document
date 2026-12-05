"""MinerU adapter: parse in a subprocess, then normalize the saved result."""

from __future__ import annotations

import importlib.metadata
import json
import mimetypes
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from modoforge_document_mineru_runtime.device import subprocess_environment
from modoforge_document_mineru_runtime.manifest import DEFAULT_CAPABILITIES
from modoforge_document_mineru_runtime.mineru_kit import find_mineru_kit, require_mineru_kit
from modoforge_document_mineru_runtime.model_assets import ensure_models
from modoforge_document_mineru_runtime.providers.normalize import normalize_content_list
from modoforge_document_mineru_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    ProviderExecutionError,
)


MINERU_SERIES = "4.3"
PAGE_SUFFIXES = frozenset({".pdf", ".png", ".jpg", ".jpeg"})
# MinerU converts these formats without models and accepts no tier or OCR mode for them.
NATIVE_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx"})
NATIVE_TIER = "flash"
ARTIFACT_KINDS = {
    "markdown.md": "markdown",
    "middle_json.json": "middle",
    "structured_content.json": "structured-content",
    "content_list.json": "content-list",
}


class MinerURuntimeProvider:
    name = "mineru"

    def analyze(
        self,
        *,
        input_path: Path,
        output_dir: Path,
        model: str,
        device: str,
        mode: str,
        caps: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        _reject_capability_overrides(caps)
        suffix = input_path.suffix.lower()
        if suffix in NATIVE_SUFFIXES:
            tier, options = NATIVE_TIER, []
        elif suffix in PAGE_SUFFIXES:
            ensure_models(RUNTIME.models_root, model)
            tier, options = model, ["--tier", model, "--ocr-mode", mode]
        else:
            raise InvalidArgumentError(
                f"unsupported input format: {input_path.name}", reason="unsupported_input_format"
            )
        artifact_dir = output_dir / self.name / input_path.stem
        artifact_dir.mkdir(parents=True, exist_ok=True)
        command = [
            require_mineru_kit(), "parse", str(input_path),
            "-o", str(artifact_dir), "--format", "zip", *options,
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            # Models are prepared above; parsing itself never downloads.
            env={**subprocess_environment(device), "MINERU_MODEL_SOURCE": "local"},
        )
        if completed.returncode != 0:
            # MinerU logs progress on stderr and ends with the error.
            raise ProviderExecutionError(
                f"MinerU exited with status {completed.returncode}: "
                f"{completed.stderr.strip()[-2000:]}",
                reason="mineru_analysis_failed",
            )
        files = _extract_archive(artifact_dir / f"{input_path.stem}.zip")
        middle = json.loads((artifact_dir / "middle_json.json").read_text(encoding="utf-8"))
        content_list = _render_content_list(middle)
        content_list_path = artifact_dir / "content_list.json"
        content_list_path.write_text(
            json.dumps(content_list, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return normalize_content_list(
            content_list,
            source_path=input_path,
            model=tier,
            markdown=(artifact_dir / "markdown.md").read_text(encoding="utf-8"),
            artifacts=[_artifact(path) for path in (*files, content_list_path)],
            raw_files={
                "content_list": content_list,
                "middle": middle,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        )

    def health_check(self) -> tuple[bool, str]:
        executable = find_mineru_kit()
        if executable is None:
            return False, "mineru-kit executable not found"
        try:
            version = importlib.metadata.version("mineru")
        except importlib.metadata.PackageNotFoundError:
            return False, "mineru is not installed"
        if not version.startswith(f"{MINERU_SERIES}."):
            return False, f"mineru {version} is installed, {MINERU_SERIES}.x is required"
        return True, f"mineru={version}, mineru-kit={executable}"

    def download_model(self, *, model: str) -> None:
        ensure_models(RUNTIME.models_root, model)


def _reject_capability_overrides(caps: dict[str, bool] | None) -> None:
    """MinerU has no switch for a single capability, so every override is an error."""
    for capability in caps or ():
        if capability not in DEFAULT_CAPABILITIES:
            raise InvalidArgumentError(
                f"document capability is not supported: {capability}",
                reason="capability_not_supported",
            )
        raise InvalidArgumentError(
            f"document capability cannot be controlled independently: {capability}",
            reason="capability_not_controllable",
        )


def _extract_archive(archive: Path) -> list[Path]:
    """Unpack MinerU's result archive next to it and return the extracted files."""
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(archive.parent)
        members = [member for member in bundle.infolist() if not member.is_dir()]
    archive.unlink()
    return [archive.parent / member.filename for member in members]


def _render_content_list(middle: dict[str, Any]) -> list[dict[str, Any]]:
    """Render MinerU's middle JSON as the flat content list this runtime normalizes."""
    from mineru.parser import ParseResult
    from mineru.render import RenderFormat, render

    return render(ParseResult.from_dict(middle).middle_json, RenderFormat.CONTENT_LIST)


def _artifact(path: Path) -> dict[str, str]:
    return {
        "kind": "image" if path.parent.name == "images" else ARTIFACT_KINDS.get(path.name, "file"),
        "path": str(path),
        "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    }


__all__ = ["MinerURuntimeProvider"]
