"""Contract tests for the standalone PaddleOCR-VL document runtime."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from modoforge_document_paddleocr_vl_runtime import cli, model_assets
from modoforge_document_paddleocr_vl_runtime.manifest import PROVIDERS, model_scan_rules
from modoforge_document_paddleocr_vl_runtime.model_selection import (
    InvalidArgumentError,
    resolve_model,
)
from modoforge_document_paddleocr_vl_runtime.providers import paddleocr_vl
from modoforge_document_paddleocr_vl_runtime.providers.paddleocr_vl import (
    PaddleOCRVLRuntimeProvider,
)
from modoforge_document_paddleocr_vl_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import ProviderExecutionError
from modoforge_runtime_common.runtime_cli import RuntimeCLI


def _install_module_tree(monkeypatch, path: str, **attrs: object) -> types.ModuleType:
    parts = path.split(".")
    parent: types.ModuleType | None = None
    for index in range(len(parts)):
        name = ".".join(parts[: index + 1])
        is_leaf = index == len(parts) - 1
        existing = sys.modules.get(name)
        if not is_leaf and isinstance(existing, types.ModuleType) and getattr(existing, "_test_stub", False):
            module = existing
        else:
            module = types.ModuleType(name)
            setattr(module, "_test_stub", True)
            monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, parts[index], module)
        parent = module
    assert parent is not None
    vars(parent).update(attrs)
    return parent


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


def _populate(directory: Path, name: str) -> None:
    (directory / name).mkdir(parents=True)
    for filename, size in model_assets.FILE_SIZES[name].items():
        with (directory / name / filename).open("wb") as artifact:
            artifact.truncate(size)


def test_runtime_uses_official_full_pipeline_and_public_wire_contract(
    monkeypatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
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
    restructured = _FakeResult("document", 0, [], "# Document\n\nMerged table across pages")

    class FakePipeline:
        instances: list[FakePipeline] = []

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

    prepared: list[Path] = []
    _install_module_tree(monkeypatch, "paddleocr", PaddleOCRVL=FakePipeline)
    monkeypatch.setattr(paddleocr_vl, "ensure_components", prepared.append)
    payload = PaddleOCRVLRuntimeProvider().analyze(
        input_path=source,
        output_dir=tmp_path / "output",
        model="PaddleOCR-VL-1.8",
        device="cpu",
        caps={"layout": False, "charts": True, "seals": True},
    )

    pipeline = FakePipeline.instances[0]
    assert prepared == [RUNTIME.models_root]
    assert pipeline.kwargs == {
        "pipeline_version": "v1.8",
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
    assert payload["pages"][0]["blocks"][1]["html"] == "<table><tr><td>A</td></tr></table>"
    assert payload["pages"][0]["blocks"][1]["table_cells"] == []
    assert payload["pages"][1]["blocks"][0]["latex"] == "x^2 + y^2"
    assert {artifact["kind"] for artifact in payload["artifacts"]} == {"html", "json", "md"}


def test_runtime_cli_and_manifest_are_canonical() -> None:
    runtime_cli = cli.build_cli()
    assert isinstance(runtime_cli, RuntimeCLI)
    assert RUNTIME.name == "document-paddleocr-vl"
    assert PROVIDERS[0]["kind"] == "document-analysis"
    assert PROVIDERS[0]["provider"] == "paddleocr-vl"
    args = runtime_cli.parser.parse_args([
        "analyze", "--provider", "paddleocr-vl", "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output", "--languages", "zh", "--languages", "en",
        "--caps", "tables=true,formulas=true",
    ])
    assert args.model is None
    assert args.languages == ["zh", "en"]
    assert args.caps == {"tables": True, "formulas": True}
    assert resolve_model(None, ()) == "PaddleOCR-VL-1.8"
    assert resolve_model("PaddleOCR-VL-1.8", ()) == "PaddleOCR-VL-1.8"
    with pytest.raises(InvalidArgumentError, match="does not accept language hints"):
        resolve_model(None, args.languages)
    help_text = runtime_cli.parser.format_help()
    for command in ("analyze", "doctor", "manifest", "providers", "models"):
        assert command in help_text


def test_model_scan_requires_every_complete_component(tmp_path: Path) -> None:
    directory = model_assets.models_directory(tmp_path)
    locate = model_scan_rules(tmp_path)[("document-analysis", "paddleocr-vl")].local_path_for
    for name in model_assets.FILE_SIZES:
        _populate(directory, name)

    assert locate("PaddleOCR-VL-1.8") is None
    bundle = model_assets.postprocess_bundle(tmp_path)
    bundle.mkdir(parents=True)
    (bundle / "bundle.json").write_text("{}", encoding="utf-8")
    assert locate("PaddleOCR-VL-1.8") == directory / "PaddleOCR-VL-1.8"

    (directory / "PP-DocLayoutV4" / "inference.pdiparams").write_bytes(b"partial")
    assert locate("PaddleOCR-VL-1.8") is None


def test_model_pull_replaces_partial_components_without_loading_the_pipeline(
    monkeypatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    models_root = RUNTIME.models_root
    directory = model_assets.models_directory(models_root)
    (directory / "PaddleOCR-VL-1.8").mkdir(parents=True)
    (directory / "PaddleOCR-VL-1.8" / "model.safetensors").write_bytes(b"partial")
    _populate(directory, "PP-DocLayoutV4")
    downloads: list[str] = []
    complete = False

    def get_model_path(name: str) -> None:
        downloads.append(name)
        component = name.removesuffix("-0.9B")
        assert not (directory / component).exists()
        if complete:
            _populate(directory, component)

    def download_official_bundle() -> None:
        downloads.append("bundle")
        bundle = model_assets.postprocess_bundle(models_root)
        bundle.mkdir(parents=True)
        (bundle / "bundle.json").write_text("{}", encoding="utf-8")

    _install_module_tree(
        monkeypatch,
        "paddlex.inference.utils.official_models",
        official_models=types.SimpleNamespace(get_model_path=get_model_path),
    )
    _install_module_tree(
        monkeypatch,
        "paddlex.inference.pipelines.paddleocr_vl.doc_postprocess.models",
        ModelBundleError=RuntimeError,
        download_official_bundle=download_official_bundle,
    )
    provider = PaddleOCRVLRuntimeProvider()

    with pytest.raises(ProviderExecutionError) as failure:
        provider.download_model(model="PaddleOCR-VL-1.8")
    assert failure.value.reason == "paddleocr_vl_model_incomplete"
    assert model_assets.installed_model(models_root) is None

    complete = True
    provider.download_model(model="PaddleOCR-VL-1.8")
    provider.download_model(model="PaddleOCR-VL-1.8")
    assert downloads == ["PaddleOCR-VL-1.8-0.9B", "PaddleOCR-VL-1.8-0.9B", "bundle"]
    assert model_assets.installed_model(models_root) == directory / "PaddleOCR-VL-1.8"


def test_unknown_provider_is_an_argument_error(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    status = cli.main([
        "analyze", "--provider", "other", "--input", str(tmp_path / "missing.pdf"),
        "--output-dir", str(tmp_path),
    ])

    assert status == 20
    assert "unknown provider identity" in capsys.readouterr().err
