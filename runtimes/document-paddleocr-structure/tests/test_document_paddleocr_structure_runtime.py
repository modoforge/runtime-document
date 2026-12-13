"""Contract tests for the standalone PaddleOCR-Structure document runtime."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from modoforge_document_paddleocr_structure_runtime import (
    cli,
    manifest,
    model_selection,
)
from modoforge_document_paddleocr_structure_runtime.providers import (
    normalize,
    paddleocr_structure,
)


def test_ppstructure_result_is_normalized_without_losing_structure() -> None:
    payload = normalize.normalize_pages(
        [
            {
                "res": {
                    "page_index": 0,
                    "width": 1200,
                    "height": 1600,
                    "parsing_res_list": [
                        {
                            "block_id": 4,
                            "block_order": 0,
                            "block_label": "doc_title",
                            "block_content": "Document title",
                            "block_bbox": [10, 20, 1100, 120],
                        },
                        {
                            "block_id": 8,
                            "block_order": 1,
                            "block_label": "table",
                            "block_content": "<table></table>",
                            "block_bbox": [40, 300, 900, 700],
                        },
                        {
                            "block_id": 9,
                            "block_order": 2,
                            "block_label": "formula",
                            "block_content": "x^2",
                            "block_bbox": [100, 800, 500, 900],
                        },
                    ],
                    "table_res_list": [
                        {
                            "pred_html": "<table><tr><td>A</td></tr></table>",
                            "cell_box_list": [[40, 300, 900, 700]],
                        }
                    ],
                    "formula_res_list": [
                        {
                            "rec_formula": "x^2",
                            "rec_polys": [[100, 800], [500, 800], [500, 900], [100, 900]],
                            "formula_region_id": 9,
                        }
                    ],
                }
            }
        ],
        provider="paddleocr-structure",
        model="PP-OCRv6_small",
        source_path=Path("paper.pdf"),
        markdown_pages=["# Document title"],
        artifacts=[{"kind": "json", "path": "output/page-0.json"}],
    )

    page = payload["pages"][0]
    assert [block["reading_order"] for block in page["blocks"]] == [0, 1, 2]
    assert page["blocks"][1]["id"] == "page-0-block-8"
    assert page["blocks"][1]["html"] == "<table><tr><td>A</td></tr></table>"
    assert page["blocks"][1]["metadata"]["cell_boxes"] == [[40, 300, 900, 700]]
    assert page["blocks"][2]["latex"] == "x^2"
    assert page["blocks"][2]["polygon"][2] == [500.0, 900.0]
    assert payload["markdown"] == "# Document title"
    assert payload["artifacts"][0]["kind"] == "json"
    assert payload["raw"]["pages"][0]["res"]["table_res_list"] == [{
        "pred_html": "<table><tr><td>A</td></tr></table>",
        "cell_box_list": [[40, 300, 900, 700]],
    }]


@pytest.mark.parametrize("merged", ["page 0\n\npage 1", {"markdown_texts": "page 0\n\npage 1"}])
def test_ppstructure_provider_uses_official_pipeline_and_saves_artifacts(
    monkeypatch, tmp_path: Path, merged,
) -> None:
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF")

    class FakeResult:
        def __init__(self, page_index: int) -> None:
            self.json = {
                "res": {
                    "page_index": page_index,
                    "width": 100,
                    "height": 200,
                    "parsing_res_list": [
                        {
                            "block_id": 0,
                            "block_order": 0,
                            "block_label": "text",
                            "block_content": f"page {page_index}",
                            "block_bbox": [0, 0, 50, 20],
                        }
                    ],
                }
            }
            self.markdown = {"markdown_texts": f"page {page_index}"}
            self.saved: list[str] = []

        def save_to_json(self, *, save_path: Path) -> None:
            self.saved.append("json")
            (save_path / f"page-{self.json['res']['page_index']}.json").write_text("{}", encoding="utf-8")

        def save_to_markdown(self, *, save_path: Path) -> None:
            self.saved.append("markdown")
            (save_path / f"page-{self.json['res']['page_index']}.md").write_text("page", encoding="utf-8")

        def save_to_html(self, *, save_path: Path) -> None:
            self.saved.append("html")
            (save_path / f"page-{self.json['res']['page_index']}.html").write_text("<p>page</p>", encoding="utf-8")

    page_results = [FakeResult(0), FakeResult(1)]

    class FakePipeline:
        instances: list[FakePipeline] = []

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.predict_calls: list[dict[str, object]] = []
            self.concatenate_calls: list[list[dict[str, str]]] = []
            self.instances.append(self)

        def predict(self, **kwargs):
            self.predict_calls.append(kwargs)
            return page_results

        def concatenate_markdown_pages(self, pages):
            self.concatenate_calls.append(pages)
            return merged

    paddleocr_mod = types.ModuleType("paddleocr")
    paddleocr_mod.PPStructureV3 = FakePipeline
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr_mod)

    provider = paddleocr_structure.PaddleOCRStructureRuntimeProvider()
    payload = provider.analyze(
        input_path=source,
        output_dir=tmp_path / "output",
        model="PP-OCRv6_small",
        device="cpu",
        caps={"tables": False, "seals": True},
    )

    pipeline = FakePipeline.instances[0]
    assert pipeline.kwargs == {
        "device": "cpu",
        "text_detection_model_name": "PP-OCRv6_small_det",
        "text_recognition_model_name": "PP-OCRv6_small_rec",
        "use_table_recognition": False,
        "use_seal_recognition": True,
    }
    assert pipeline.predict_calls == [{
        "input": str(source),
        "use_table_recognition": False,
        "use_seal_recognition": True,
    }]
    assert pipeline.concatenate_calls == [[result.markdown for result in page_results]]
    assert all(result.saved == ["json", "markdown", "html"] for result in page_results)
    assert payload["markdown"] == "page 0\n\npage 1"
    assert any(artifact["path"].endswith("document.md") for artifact in payload["artifacts"])
    assert len(payload["pages"]) == 2
    assert payload["pages"][1]["blocks"][0]["text"] == "page 1"

    # Omitted caps preserve pipeline defaults (no capability override kwargs forwarded).
    provider.analyze(
        input_path=source,
        output_dir=tmp_path / "output-default",
        model="PP-OCRv6_small",
        device="cpu",
        caps=None,
    )
    default_pipeline = FakePipeline.instances[-1]
    assert default_pipeline.kwargs == {
        "device": "cpu",
        "text_detection_model_name": "PP-OCRv6_small_det",
        "text_recognition_model_name": "PP-OCRv6_small_rec",
    }
    assert default_pipeline.predict_calls == [{"input": str(source)}]


def test_ppstructure_model_resolution_validates_recognizer_languages() -> None:
    assert model_selection.resolve_model(None, ()) == "PP-OCRv6_small"
    assert model_selection.resolve_model(None, ("zh-TW", "en", "fr", "ja")) == "PP-OCRv6_small"
    assert model_selection.resolve_model("PP-OCRv6_tiny", ("en", "sr-Latn")) == "PP-OCRv6_tiny"
    assert model_selection.resolve_ocr_model_names("PP-OCRv6_medium") == (
        "PP-OCRv6_medium_det", "PP-OCRv6_medium_rec",
    )
    with pytest.raises(model_selection.InvalidArgumentError, match="unsupported PP-StructureV3 model"):
        model_selection.resolve_model("PP-StructureV3", ())
    for model, languages in (
        ("PP-OCRv6_tiny", ("ja",)),
        ("PP-OCRv6_small", ("ar",)),
        (None, ("en", "ko")),
        (None, ("sr-Cyrl",)),
    ):
        with pytest.raises(model_selection.InvalidArgumentError) as failure:
            model_selection.resolve_model(model, languages)
        assert failure.value.reason == "languages_unsupported"
    with pytest.raises(model_selection.InvalidArgumentError, match="must be unique"):
        model_selection.resolve_model(None, ("en", "EN"))


def test_ppstructure_cli_accepts_languages_and_caps() -> None:
    runtime_cli = cli.build_cli()
    args = runtime_cli.parser.parse_args([
        "analyze", "--provider", "paddleocr-structure", "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output", "--languages", "zh", "--languages", "en",
        "--caps", "formulas=false,charts=true",
    ])

    assert args.model is None
    assert args.languages == ["zh", "en"]
    assert args.caps == {"formulas": False, "charts": True}

    default_args = runtime_cli.parser.parse_args([
        "analyze", "--provider", "paddleocr-structure", "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output",
    ])
    assert default_args.caps is None

    for bad_caps in ("tables", "tables=true,tables=false"):
        with pytest.raises(SystemExit) as exc:
            runtime_cli.parser.parse_args([
                "analyze", "--provider", "paddleocr-structure", "--input", "/tmp/source.pdf",
                "--output-dir", "/tmp/output", "--caps", bad_caps,
            ])
        assert exc.value.code == 2


def test_ppstructure_model_scan_requires_detection_and_recognition(tmp_path: Path) -> None:
    rule = manifest.model_scan_rules(tmp_path)[("document-analysis", "paddleocr-structure")]
    models_root = tmp_path / "_cache" / "paddlex" / "official_models"
    detection_path = models_root / "PP-OCRv6_small_det"
    recognition_path = models_root / "PP-OCRv6_small_rec"
    detection_path.mkdir(parents=True)
    (detection_path / "inference.json").write_text("{}", encoding="utf-8")

    assert rule.local_path_for("PP-OCRv6_small") is None

    recognition_path.mkdir()
    (recognition_path / "inference.json").write_text("{}", encoding="utf-8")
    assert rule.local_path_for("PP-OCRv6_small") == recognition_path


def test_unknown_provider_is_an_argument_error(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    status = cli.main([
        "analyze", "--provider", "other", "--input", str(tmp_path / "missing.pdf"),
        "--output-dir", str(tmp_path),
    ])

    assert status == 20
    assert "unknown provider identity" in capsys.readouterr().err
