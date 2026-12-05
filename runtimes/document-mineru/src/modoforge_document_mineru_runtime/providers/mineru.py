"""Official MinerU 3.4 CLI adapter."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from modoforge_document_mineru_runtime.device import subprocess_environment
from modoforge_document_mineru_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_document_mineru_runtime.manifest import DEFAULT_CAPABILITIES
from modoforge_document_mineru_runtime.model_selection import resolve_language
from modoforge_document_mineru_runtime.providers.base import DocumentAnalysisRuntimeProvider
from modoforge_document_mineru_runtime.providers.normalize import normalize_content_list


class MinerURuntimeProvider(DocumentAnalysisRuntimeProvider):
    name = "mineru"

    def analyze(
        self,
        *,
        input_path: Path,
        output_dir: Path,
        model: str,
        engine: str,
        device: str,
        languages: tuple[str, ...],
        mode: str,
        caps: dict[str, bool] | None = None,
        effort: str = "medium",
    ) -> dict[str, Any]:
        _validate_caps(caps)
        executable = _require_executable("mineru")
        artifact_dir = output_dir / self.name / input_path.stem
        artifact_dir.mkdir(parents=True, exist_ok=True)
        command = build_mineru_command(
            executable=executable,
            input_path=input_path,
            output_dir=artifact_dir,
            engine=engine,
            mode=mode,
            language_group=resolve_language(languages),
            caps=caps,
            effort=effort,
        )
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env=subprocess_environment(device),
            )
        except OSError as exc:
            raise ProviderExecutionError(
                f"failed to start MinerU: {exc}", reason="mineru_start_failed"
            ) from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise ProviderExecutionError(
                f"MinerU exited with status {completed.returncode}: {detail or 'no diagnostic output'}",
                reason="mineru_analysis_failed",
            )
        content_path = _find_content_list(artifact_dir, input_path.stem)
        content_list = _read_json(content_path)
        if not isinstance(content_list, list) or not all(isinstance(item, dict) for item in content_list):
            raise ProviderExecutionError(
                f"MinerU content list is not a list of objects: {content_path}",
                reason="mineru_result_invalid",
            )
        files = _related_files(content_path.parent, input_path.stem)
        raw_files = {
            "content_list": content_list,
            "middle": _optional_json(files, "middle"),
            "model": _optional_json(files, "model"),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        markdown_path = files.get("markdown")
        markdown = markdown_path.read_text(encoding="utf-8") if markdown_path else None
        return normalize_content_list(
            content_list,
            source_path=input_path,
            model=model,
            markdown=markdown,
            artifacts=_artifacts(content_path.parent),
            raw_files=raw_files,
        )

    def health_check(self) -> tuple[bool, str]:
        executable = _find_executable("mineru")
        downloader = _find_executable("mineru-models-download")
        if not executable:
            return False, "mineru executable not found"
        return True, f"mineru={executable}, models-download={downloader or 'missing'}"

    def download_model(self, *, model: str, device: str) -> None:
        executable = _require_executable("mineru-models-download")
        attempted_sources = ("auto", "modelscope")
        for source in attempted_sources:
            completed = subprocess.run(
                [executable, "--source", source, "--model_type", model],
                check=False,
                env=subprocess_environment(device),
            )
            if completed.returncode == 0:
                return
        raise ProviderExecutionError(
            f"mineru-models-download failed for sources {', '.join(attempted_sources)} "
            f"with status {completed.returncode}",
            reason="mineru_model_download_failed",
        )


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


def build_mineru_command(
    *,
    executable: str,
    input_path: Path,
    output_dir: Path,
    engine: str,
    mode: str,
    language_group: str | None,
    caps: dict[str, bool] | None = None,
    effort: str = "medium",
) -> list[str]:
    command = [executable, "-p", str(input_path), "-o", str(output_dir), "-b", engine]
    if engine in {"pipeline", "hybrid-engine"} and mode != "auto":
        command.extend(["-m", mode])
    if engine == "pipeline" and language_group:
        command.extend(["-l", language_group])
    if engine == "hybrid-engine":
        command.extend(["--effort", effort])
    for capability, option in (("formulas", "--formula"), ("tables", "--table")):
        if caps is not None and capability in caps:
            command.extend([option, str(caps[capability]).lower()])
    return command


def _find_executable(name: str) -> str | None:
    runtime_executable = Path(sys.executable).parent / name
    if runtime_executable.is_file() and os.access(runtime_executable, os.X_OK):
        return str(runtime_executable)
    return shutil.which(name)


def _require_executable(name: str) -> str:
    executable = _find_executable(name)
    if executable:
        return executable
    raise MissingDependencyError(
        f"required MinerU executable is not installed: {name}",
        reason="mineru_dependency_missing",
    )


def _find_content_list(output_dir: Path, source_stem: str) -> Path:
    candidates = sorted(
        path for path in output_dir.rglob("*_content_list.json")
        if not path.name.endswith("_content_list_v2.json")
    )
    preferred = [path for path in candidates if path.name == f"{source_stem}_content_list.json"]
    selected = preferred or candidates
    if len(selected) != 1:
        raise ProviderExecutionError(
            f"expected one MinerU *_content_list.json under {output_dir}, found {len(selected)}",
            reason="mineru_result_missing" if not selected else "mineru_result_ambiguous",
        )
    return selected[0]


def _related_files(root: Path, source_stem: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    expected = {
        "middle": f"{source_stem}_middle.json",
        "model": f"{source_stem}_model.json",
        "markdown": f"{source_stem}.md",
    }
    for key, name in expected.items():
        matches = sorted(root.rglob(name))
        if len(matches) == 1:
            result[key] = matches[0]
    return result


def _optional_json(files: dict[str, Path], key: str) -> Any:
    path = files.get(key)
    return _read_json(path) if path else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProviderExecutionError(
            f"failed to read MinerU JSON {path}: {exc}", reason="mineru_result_invalid"
        ) from exc


def _artifacts(root: Path) -> list[dict[str, str]]:
    media_types = {
        ".json": "application/json", ".md": "text/markdown", ".pdf": "application/pdf",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    }
    return [
        {
            "kind": _artifact_kind(path),
            "path": str(path),
            "media_type": media_types.get(path.suffix.lower(), "application/octet-stream"),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def _artifact_kind(path: Path) -> str:
    for suffix, kind in (
        ("_content_list.json", "content-list"), ("_middle.json", "middle"),
        ("_model.json", "model"), ("_layout.pdf", "layout-visualization"),
        ("_span.pdf", "span-visualization"),
    ):
        if path.name.endswith(suffix):
            return kind
    if path.suffix.lower() == ".md":
        return "markdown"
    if "images" in path.parts:
        return "image"
    return path.suffix.removeprefix(".") or "file"


__all__ = ["MinerURuntimeProvider", "build_mineru_command"]