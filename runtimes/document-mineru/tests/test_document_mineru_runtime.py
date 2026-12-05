from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
import pytest


cli = importlib.import_module("modoforge_document_mineru_runtime.cli")
mineru_provider = importlib.import_module("modoforge_document_mineru_runtime.providers.mineru")
normalize = importlib.import_module("modoforge_document_mineru_runtime.providers.normalize")
model_selection = importlib.import_module("modoforge_document_mineru_runtime.model_selection")

MinerURuntimeProvider = mineru_provider.MinerURuntimeProvider
build_mineru_command = mineru_provider.build_mineru_command
normalize_content_list = normalize.normalize_content_list


def test_content_list_normalization_preserves_page_geometry_and_tables(tmp_path: Path) -> None:
    source = tmp_path / "sample.pdf"
    payload = normalize_content_list(
        [
            {"type": "text", "text": "Heading", "page_idx": 0, "bbox": [1, 2, 9, 10]},
            {
                "type": "table",
                "table_caption": "Totals",
                "table_body": "<table><tr><td>42</td></tr></table>",
                "page_idx": 0,
                "bbox": [2, 12, 20, 30],
            },
            {"type": "equation", "text": "x^2", "page_idx": 1, "bbox": [3, 4, 8, 9]},
        ],
        source_path=source,
        model="pipeline",
        markdown="# Heading",
        artifacts=[{"kind": "markdown", "path": "/out/sample.md", "media_type": "text/markdown"}],
        raw_files={"content_list": [{"type": "text"}]},
    )


    assert payload["provider"] == "mineru"
    assert payload["model"] == "pipeline"
    assert len(payload["pages"]) == 2
    assert payload["pages"][0]["width"] == 1000
    assert payload["pages"][0]["height"] == 1000
    assert payload["pages"][0]["unit"] == "normalized"
    assert payload["pages"][0]["blocks"][0]["polygon"] == [[1, 2], [9, 2], [9, 10], [1, 10]]
    assert payload["pages"][0]["blocks"][1]["html"] == "<table><tr><td>42</td></tr></table>"
    assert payload["pages"][0]["blocks"][1]["table_cells"] == []
    assert payload["pages"][1]["blocks"][0]["latex"] == "x^2"
    assert payload["markdown"] == "# Heading"


def test_official_mineru_command_maps_mode_and_language(tmp_path: Path) -> None:
    command = build_mineru_command(
        executable="/usr/local/bin/mineru",
        input_path=tmp_path / "input.pdf",
        output_dir=tmp_path / "output",
        engine="pipeline",
        mode="ocr",
        language_group="ch",
    )

    assert command == [
        "/usr/local/bin/mineru",
        "-p", str(tmp_path / "input.pdf"),
        "-o", str(tmp_path / "output"),
        "-b", "pipeline",
        "-m", "ocr",
        "-l", "ch",
    ]


def test_official_mineru_command_maps_vlm_and_hybrid_backends(tmp_path: Path) -> None:
    common = {
        "executable": "/usr/local/bin/mineru",
        "input_path": tmp_path / "input.pdf",
        "output_dir": tmp_path / "output",
        "mode": "ocr",
        "language_group": "ch",
    }

    vlm = build_mineru_command(**common, engine="vlm-engine")
    hybrid = build_mineru_command(
        **common,
        engine="hybrid-engine",
        effort="high",
    )

    assert vlm == [
        "/usr/local/bin/mineru", "-p", str(tmp_path / "input.pdf"),
        "-o", str(tmp_path / "output"), "-b", "vlm-engine",
    ]
    assert hybrid == [
        "/usr/local/bin/mineru", "-p", str(tmp_path / "input.pdf"),
        "-o", str(tmp_path / "output"), "-b", "hybrid-engine",
        "-m", "ocr", "--effort", "high",
    ]


def test_mineru_model_resolution_uses_official_language_groups() -> None:
    assert model_selection.resolve_model(None, ()) == "pipeline"
    assert model_selection.resolve_model(None, ("zh-Hant",)) == "pipeline"
    with pytest.raises(model_selection.InvalidArgumentError, match="does not support languages: ka"):
        model_selection.resolve_model("pipeline", ("ka",))
    assert model_selection.resolve_model("vlm", ()) == "vlm"
    assert model_selection.resolve_language(("en-US",)) == "ch"
    assert model_selection.resolve_language(("ku-Arab",)) == "arabic"
    assert model_selection.resolve_language(("hi",)) == "devanagari"
    assert model_selection.resolve_language(("kn",)) == "ka"
    with pytest.raises(model_selection.InvalidArgumentError, match="at most one"):
        model_selection.resolve_model(None, ("zh", "en"))
    with pytest.raises(model_selection.InvalidArgumentError, match="does not support language hint: ka"):
        model_selection.resolve_language(("ka",))


def test_provider_runs_official_cli_and_preserves_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF")
    output = tmp_path / "output"
    artifact_dir = output / "mineru" / "paper"
    result_dir = artifact_dir / "paper" / "auto"
    result_dir.mkdir(parents=True)
    (result_dir / "paper_content_list.json").write_text(
        json.dumps([{"type": "text", "text": "Body", "page_idx": 0, "bbox": [0, 0, 1000, 1000]}]),
        encoding="utf-8",
    )
    (result_dir / "paper_content_list_v2.json").write_text("[]", encoding="utf-8")
    (result_dir / "paper_middle.json").write_text(
        json.dumps({"pdf_info": [{"page_idx": 0, "page_size": [612, 792]}]}),
        encoding="utf-8",
    )
    (result_dir / "paper_model.json").write_text("[]", encoding="utf-8")
    (result_dir / "paper.md").write_text("Body", encoding="utf-8")
    (result_dir / "paper_layout.pdf").write_bytes(b"%PDF")
    (result_dir / "images").mkdir()
    (result_dir / "images" / "figure.png").write_bytes(b"png")
    calls: list[list[str]] = []

    monkeypatch.setattr(
        "modoforge_document_mineru_runtime.providers.mineru.shutil.which",
        lambda name: f"/runtime/bin/{name}",
    )

    def fake_run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"] is False
        assert kwargs["capture_output"] is True
        return subprocess.CompletedProcess(command, 0, stdout="completed", stderr="")

    monkeypatch.setattr(
        "modoforge_document_mineru_runtime.providers.mineru.subprocess.run", fake_run
    )

    payload = MinerURuntimeProvider().analyze(
        input_path=source,
        output_dir=output,
        model="pipeline",
        engine="pipeline",
        device="cpu",
        languages=(),
        mode="auto",
    )

    assert calls == [[
        "/runtime/bin/mineru", "-p", str(source), "-o", str(artifact_dir), "-b", "pipeline",
    ]]
    assert payload["raw"]["middle"]["pdf_info"][0]["page_size"] == [612, 792]
    assert payload["raw"]["model"] == []
    assert payload["pages"][0]["width"] == 1000
    assert payload["pages"][0]["height"] == 1000
    assert payload["pages"][0]["unit"] == "normalized"
    assert {artifact["kind"] for artifact in payload["artifacts"]} >= {
        "content-list", "middle", "model", "markdown", "layout-visualization", "image",
    }
    assert any(
        artifact["path"].endswith("content_list_v2.json")
        for artifact in payload["artifacts"]
    )


def test_runtime_cli_registers_document_commands() -> None:
    runtime_cli = cli.build_cli()

    analyze_args = runtime_cli.parser.parse_args([
        "analyze",
        "--provider", "mineru",
        "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output",
        "--languages", "zh",
        "--languages", "en",
        "--caps", "tables=true,formulas=true",
    ])
    models_args = runtime_cli.parser.parse_args([
        "models", "pull", "--model", "pipeline",
    ])

    assert analyze_args.model is None
    assert analyze_args.languages == ["zh", "en"]
    assert analyze_args.mode == "auto"
    assert analyze_args.engine == "pipeline"
    assert analyze_args.device == "auto"
    assert analyze_args.caps == {"tables": True, "formulas": True}
    assert models_args.model == "pipeline"


def test_mineru_maps_capability_overrides_to_official_cli(tmp_path: Path) -> None:
    command = build_mineru_command(
        executable="/usr/local/bin/mineru",
        input_path=tmp_path / "input.pdf",
        output_dir=tmp_path / "output",
        engine="pipeline",
        mode="auto",
        language_group="ch",
        caps={"tables": False, "formulas": False},
    )

    assert command[-4:] == ["--formula", "false", "--table", "false"]
    with pytest.raises(mineru_provider.InvalidArgumentError, match="cannot be controlled"):
        mineru_provider._validate_caps({"layout": False})


@pytest.mark.parametrize(
    ("model", "model_type"),
    (("pipeline", "pipeline"), ("vlm", "vlm")),
)
def test_models_pull_uses_official_noninteractive_downloader(
    monkeypatch, model: str, model_type: str
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(mineru_provider.shutil, "which", lambda _name: "/runtime/bin/mineru-models-download")
    monkeypatch.setattr(
        mineru_provider.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or subprocess.CompletedProcess(command, 0),
    )

    MinerURuntimeProvider().download_model(model=model, device="cpu")

    assert calls == [[
        "/runtime/bin/mineru-models-download",
        "--source", "auto",
        "--model_type", model_type,
    ]]


def test_models_pull_retries_official_downloader_with_modelscope(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        mineru_provider,
        "_require_executable",
        lambda _name: "/runtime/bin/mineru-models-download",
    )

    def fake_run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1 if len(calls) == 1 else 0)

    monkeypatch.setattr(mineru_provider.subprocess, "run", fake_run)

    MinerURuntimeProvider().download_model(model="pipeline", device="cpu")

    assert [command[2] for command in calls] == ["auto", "modelscope"]
    assert all(command[3:] == ["--model_type", "pipeline"] for command in calls)


def test_mineru_resolves_companion_executable_from_runtime_venv(
    tmp_path: Path, monkeypatch
) -> None:
    runtime_bin = tmp_path / ".venv" / "bin"
    runtime_bin.mkdir(parents=True)
    python = runtime_bin / "python"
    downloader = runtime_bin / "mineru-models-download"
    downloader.write_text("#!/bin/sh\n", encoding="utf-8")
    downloader.chmod(0o755)
    monkeypatch.setattr(mineru_provider.sys, "executable", str(python))
    monkeypatch.setattr(mineru_provider.shutil, "which", lambda _name: None)

    assert mineru_provider._require_executable("mineru-models-download") == str(downloader)


def test_model_scan_reads_official_mineru_config(tmp_path: Path) -> None:
    manifest = importlib.import_module("modoforge_document_mineru_runtime.manifest")
    model_scan = importlib.import_module("modoforge_runtime_common.model_scan")
    pipeline_dir = (
        tmp_path / "_cache" / "modelscope" / "models"
        / "OpenDataLab--PDF-Extract-Kit-1.0" / "snapshots" / "master"
    )
    pipeline_dir.mkdir(parents=True)
    (pipeline_dir / "model.bin").write_bytes(b"model")
    vlm_dir = tmp_path / "downloaded" / "vlm"
    vlm_dir.mkdir(parents=True)
    (tmp_path / "mineru.json").write_text(
        json.dumps({
            "models-dir": {
                "pipeline": str(pipeline_dir),
                "vlm": str(vlm_dir),
            },
        }),
        encoding="utf-8",
    )

    rule = manifest.model_scan_rules(tmp_path)[("document-analysis", "mineru")]

    assert rule.local_path_for("pipeline") == pipeline_dir
    assert rule.local_path_for("vlm") == vlm_dir
    assert rule.cache_kinds == ()
    assert rule.custom_path_roots == ()

    result = model_scan.scan_runtime_models(rule, ("pipeline", "vlm"))

    assert result.validated_paths == {"pipeline": pipeline_dir}
    assert result.custom == {}