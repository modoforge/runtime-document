from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

cli = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.cli")
hpd = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.providers.hpd")
manifest = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.manifest")
model_selection = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.model_selection")
normalize = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.providers.normalize")
runtime = importlib.import_module("modoforge_document_paddleocr_hpd_runtime.runtime")

HPDParsingRuntimeProvider = hpd.HPDParsingRuntimeProvider
RenderedPage = importlib.import_module(
    "modoforge_document_paddleocr_hpd_runtime.input"
).RenderedPage
normalize_document = normalize.normalize_document


def test_multiframe_tiff_is_rendered_as_ordered_pages(tmp_path: Path) -> None:
    from PIL import Image

    source = tmp_path / "multipage.tiff"
    first = Image.new("RGB", (10, 20), "white")
    second = Image.new("RGB", (30, 40), "black")
    first.save(source, save_all=True, append_images=[second])

    pages = importlib.import_module(
        "modoforge_document_paddleocr_hpd_runtime.input"
    ).render_pages(source, tmp_path / "output")

    assert [(page.index, page.width, page.height) for page in pages] == [
        (0, 10, 20), (1, 30, 40),
    ]
    assert all(page.path.is_file() for page in pages)


def test_official_block_stream_preserves_unspecified_normalized_geometry(
    tmp_path: Path,
) -> None:
    page_path = tmp_path / "page.png"
    page_path.write_bytes(b"png")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    payload = normalize_document(
        [
            "<BLOCK> text [12, 34, 456, 78] <CHILD> Heading\n"
            "<BLOCK> table [20, 100, 900, 700] <CHILD> "
            "<table><tr><td>42</td></tr></table>\n"
            "<BLOCK> display_formula [50, 720, 850, 900] <CHILD> \\[x^2\\]\n"
            "<BLOCK> chart [100, 920, 800, 1200] <CHILD> [Non-Text]"
        ],
        [RenderedPage(0, page_path, 1000, 1400)],
        source_path=tmp_path / "source.pdf",
        model="HPD-Parsing",
        artifact_dir=artifact_dir,
    )

    assert len(payload["pages"][0]["blocks"]) == 4
    text_block, table_block, formula_block, chart_block = payload["pages"][0]["blocks"]
    assert text_block["polygon"] is None
    assert text_block["metadata"] == {
        "normalized_bbox": [12, 34, 456, 78],
        "coordinate_space": "normalized_unspecified",
    }
    assert table_block["html"] == "<table><tr><td>42</td></tr></table>"
    assert formula_block["latex"] == "\\[x^2\\]"
    assert chart_block["type"] == "chart"
    assert chart_block["text"] == ""
    assert "[Non-Text]" not in payload["markdown"]
    assert payload["warnings"] == ["geometry_coordinate_space_unspecified"]

    assert payload["provider"] == "paddleocr-hpd"
    assert payload["pages"][0]["blocks"][0]["polygon"] is None
    assert payload["pages"][0]["blocks"][1]["html"] is not None
    assert payload["pages"][0]["blocks"][2]["latex"] == "\\[x^2\\]"


def test_engine_uses_official_hierarchical_vllm_configuration(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[dict] = []

    class FakeLLM:
        def __init__(self, **kwargs) -> None:
            calls.append(kwargs)

    class FakeSamplingParams:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams),
    )
    monkeypatch.setattr(hpd, "RUNTIME", types.SimpleNamespace(models_root=tmp_path))

    _, sampling_params = HPDParsingRuntimeProvider()._engine()

    assert calls == [{
        "model": "PaddlePaddle/HPD-Parsing",
        "trust_remote_code": True,
        "max_model_len": 16384,
        "limit_mm_per_prompt": {"image": 1},
        "gpu_memory_utilization": 0.9,
        "attention_backend": "FLASHINFER",
        "enable_prefix_caching": True,
        "speculative_config": {
            "method": "medusa",
            "model": "PaddlePaddle/HPD-Parsing/P-MTP",
            "num_speculative_tokens": 6,
        },
    }]
    assert sampling_params.kwargs == {"temperature": 0, "max_tokens": 8000}


def test_runtime_cli_and_manifest_are_canonical() -> None:
    runtime_cli = cli.build_cli()
    analyze_args = runtime_cli.parser.parse_args([
        "analyze",
        "--provider", "paddleocr-hpd",
        "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output",
        "--languages", "zh",
        "--languages", "en",
        "--caps", "tables=true,formulas=true",
    ])

    assert runtime.RUNTIME.name == "document-paddleocr-hpd"
    assert manifest.PROVIDERS[0]["provider"] == "paddleocr-hpd"
    assert manifest.SUPPORTED_MODELS[0]["source"] == "PaddlePaddle/HPD-Parsing"
    assert analyze_args.model is None
    assert analyze_args.languages == ["zh", "en"]
    assert analyze_args.device == "auto"
    assert analyze_args.caps == {"tables": True, "formulas": True}
    assert model_selection.resolve_model(None, ()) == "HPD-Parsing"
    with pytest.raises(model_selection.InvalidArgumentError, match="does not accept language hints"):
        model_selection.resolve_model(None, analyze_args.languages)
    for command in ("analyze", "doctor", "manifest", "providers", "models"):
        assert command in runtime_cli.parser.format_help()


def test_installer_uses_official_custom_vllm_build() -> None:
    installer = (
        ROOT / "scripts" / "install.sh"
    ).read_text(encoding="utf-8")

    assert "vllm-0.17.1+hpdparsing-cp38-abi3-manylinux_2_31_x86_64.whl" in installer
    assert 'RUNTIME_CUDA_TAGS=(cu128)' in installer
    assert 'installer_error "HPD-Parsing requires Linux x86-64' in installer
    assert "installer_log_error" not in installer