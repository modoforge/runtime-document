from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


from modoforge_document_paddleocr_vl_runtime.cli import build_cli
from modoforge_document_paddleocr_vl_runtime.manifest import PROVIDERS
from modoforge_document_paddleocr_vl_runtime.model_selection import (
    InvalidArgumentError,
    resolve_model,
)
from modoforge_document_paddleocr_vl_runtime.providers.paddleocr_vl import (
    PaddleOCRVLRuntimeProvider,
)
from modoforge_document_paddleocr_vl_runtime.runtime import RUNTIME
from modoforge_runtime_common.runtime_cli import RuntimeCLI


class _FakeResult:
    def __init__(self, name: str, page_index: int, blocks: list[dict], markdown: str) -> None:
        self.name = name
        self.json = {
            "res": {
                "page_index": page_index,
                "page_count": 2,
                "width": 1000,
                "height": 1400,
                "parsing_res_list": blocks,
            }
        }
        self.markdown = {"markdown_texts": markdown}
        self.html = {"table_0": "<table><tr><td>A</td></tr></table>"}
        self.saved: list[str] = []

    def save_to_json(self, *, save_path: Path) -> None:
        self.saved.append("json")
        (save_path / f"{self.name}.json").write_text("{}", encoding="utf-8")

    def save_to_markdown(self, *, save_path: Path) -> None:
        self.saved.append("markdown")
        (save_path / f"{self.name}.md").write_text("# page", encoding="utf-8")

    def save_to_html(self, *, save_path: Path) -> None:
        self.saved.append("html")
        (save_path / f"{self.name}.html").write_text("<table></table>", encoding="utf-8")


def test_runtime_uses_official_full_pipeline_and_public_wire_contract(
    monkeypatch, tmp_path: Path
) -> None:
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"%PDF")
    page_results = [
        _FakeResult(
            "page-0",
            0,
            [
                {
                    "block_label": "text",
                    "block_content": "hello",
                    "block_bbox": [10, 20, 100, 60],
                    "block_id": 0,
                    "block_order": 1,
                    "group_id": 0,
                },
                {
                    "block_label": "table",
                    "block_content": "<table><tr><td>A</td></tr></table>",
                    "block_bbox": [20, 100, 500, 400],
                    "block_id": 1,
                    "block_order": 2,
                    "group_id": 1,
                },
            ],
            "# Page one",
        ),
        _FakeResult(
            "page-1",
            1,
            [
                {
                    "block_label": "display_formula",
                    "block_content": "x^2 + y^2",
                    "block_polygon_points": [[20, 20], [300, 20], [300, 90], [20, 90]],
                    "block_id": 0,
                    "block_order": 1,
                    "group_id": 0,
                }
            ],
            "# Page two",
        ),
    ]
    restructured = _FakeResult(
        "document",
        0,
        [],
        "# Document\n\nMerged table across pages",
    )

    class FakePipeline:
        instances: list["FakePipeline"] = []

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.predict_calls: list[dict] = []
            self.restructure_calls: list[list[_FakeResult]] = []
            self.instances.append(self)

        def predict(self, **kwargs):
            self.predict_calls.append(kwargs)
            return page_results

        def restructure_pages(self, results):
            self.restructure_calls.append(results)
            return [restructured]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCRVL=FakePipeline))
    payload = PaddleOCRVLRuntimeProvider().analyze(
        input_path=source,
        output_dir=tmp_path / "output",
        model="PaddleOCR-VL-1.6",
        device="cpu",
        caps={"layout": False, "charts": True, "seals": True},
    )

    pipeline = FakePipeline.instances[0]
    assert pipeline.kwargs == {
        "pipeline_version": "v1.6",
        "device": "cpu",
        "use_layout_detection": False,
        "use_chart_recognition": True,
        "use_seal_recognition": True,
    }
    assert pipeline.predict_calls == [{
        "input": str(source),
        "use_layout_detection": False,
        "use_chart_recognition": True,
        "use_seal_recognition": True,
    }]
    assert pipeline.restructure_calls == [page_results]
    assert all(result.saved == ["json", "markdown", "html"] for result in page_results)
    assert restructured.saved == ["json", "markdown", "html"]
    assert payload["provider"] == "paddleocr-vl"
    assert payload["markdown"] == "# Document\n\nMerged table across pages"
    assert payload["pages"][0]["blocks"][0]["html"] is None
    assert payload["pages"][0]["blocks"][1]["html"].startswith("<table>")
    assert payload["pages"][0]["blocks"][1]["table_cells"] == []
    assert payload["pages"][1]["blocks"][0]["latex"] == "x^2 + y^2"
    assert {artifact["kind"] for artifact in payload["artifacts"]} == {"html", "json", "md"}

    assert payload["provider"] == "paddleocr-vl"
    assert payload["pages"][0]["blocks"][1]["html"] is not None
    assert payload["pages"][0]["blocks"][1]["table_cells"] == []
    assert payload["pages"][1]["blocks"][0]["latex"] == "x^2 + y^2"


def test_runtime_cli_and_manifest_are_canonical() -> None:
    cli = build_cli()
    assert isinstance(cli, RuntimeCLI)
    assert RUNTIME.name == "document-paddleocr-vl"
    assert PROVIDERS[0]["kind"] == "document-analysis"
    assert PROVIDERS[0]["provider"] == "paddleocr-vl"
    args = cli.parser.parse_args([
        "analyze", "--provider", "paddleocr-vl", "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output", "--languages", "zh", "--languages", "en",
        "--caps", "tables=true,formulas=true",
    ])
    assert args.model is None
    assert args.languages == ["zh", "en"]
    assert args.caps == {"tables": True, "formulas": True}
    assert resolve_model(None, ()) == "PaddleOCR-VL-1.6"
    assert resolve_model("PaddleOCR-VL-1.6", ()) == "PaddleOCR-VL-1.6"
    with pytest.raises(InvalidArgumentError, match="does not accept language hints"):
        resolve_model(None, args.languages)
    help_text = cli.parser.format_help()
    for command in ("analyze", "doctor", "manifest", "providers", "models"):
        assert command in help_text