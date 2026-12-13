from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

cli = importlib.import_module("modoforge_document_firered_ocr_runtime.cli")
firered = importlib.import_module("modoforge_document_firered_ocr_runtime.providers.firered")
manifest = importlib.import_module("modoforge_document_firered_ocr_runtime.manifest")
model_assets = importlib.import_module("modoforge_document_firered_ocr_runtime.model_assets")
model_selection = importlib.import_module("modoforge_document_firered_ocr_runtime.model_selection")
normalize = importlib.import_module("modoforge_document_firered_ocr_runtime.providers.normalize")
prompt = importlib.import_module("modoforge_document_firered_ocr_runtime.prompt")
runtime = importlib.import_module("modoforge_document_firered_ocr_runtime.runtime")

FireRedOCRRuntimeProvider = firered.FireRedOCRRuntimeProvider
RenderedPage = importlib.import_module(
    "modoforge_document_firered_ocr_runtime.input"
).RenderedPage
normalize_document = normalize.normalize_document


def test_multiframe_tiff_is_rendered_as_ordered_pages(tmp_path: Path) -> None:
    from PIL import Image

    source = tmp_path / "multipage.tiff"
    first = Image.new("RGB", (10, 20), "white")
    second = Image.new("RGB", (30, 40), "black")
    first.save(source, save_all=True, append_images=[second])

    pages = importlib.import_module(
        "modoforge_document_firered_ocr_runtime.input"
    ).render_pages(source, tmp_path / "output")

    assert [(page.index, page.width, page.height) for page in pages] == [
        (0, 10, 20), (1, 30, 40),
    ]
    assert all(page.path.is_file() for page in pages)


def test_official_markdown_normalization_is_consumable(tmp_path: Path) -> None:
    page_path = tmp_path / "page.png"
    page_path.write_bytes(b"png")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    markdown = "# Report\n\n$x^2$\n\n<table><tr><td>42</td></tr></table>"

    payload = normalize_document(
        [markdown],
        [RenderedPage(0, page_path, 1000, 1400)],
        source_path=tmp_path / "source.pdf",
        model="FireRed-OCR-2B",
        artifact_dir=artifact_dir,
    )

    assert payload["markdown"] == markdown
    assert payload["html"] == "<table><tr><td>42</td></tr></table>"
    assert payload["warnings"] == ["geometry_unavailable"]
    assert payload["pages"][0]["blocks"][0]["polygon"] is None
    assert payload["pages"][0]["blocks"][0]["metadata"] == {
        "geometry_available": False
    }

    assert payload["provider"] == "firered-ocr"
    assert payload["model"] == "FireRed-OCR-2B"
    assert payload["pages"][0]["blocks"][0]["markdown"] == markdown
    assert payload["pages"][0]["blocks"][0]["polygon"] is None


def test_inference_uses_official_conversation_and_generation_contract(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"png")

    class FakeInputs(dict):
        input_ids = [[1, 2, 3]]

        def to(self, device):
            assert device == "cuda:0"
            return self

    class FakeProcessor:
        def __init__(self) -> None:
            self.messages = None
            self.decode_call = None

        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            assert kwargs == {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": True,
                "return_tensors": "pt",
            }
            return FakeInputs(input_ids=FakeInputs.input_ids)

        def batch_decode(self, token_ids, **kwargs):
            self.decode_call = (token_ids, kwargs)
            return ["# Parsed"]

    class FakeModel:
        device = "cuda:0"

        def generate(self, **kwargs):
            assert kwargs == {"input_ids": [[1, 2, 3]], "max_new_tokens": 8192}
            return [[1, 2, 3, 4, 5]]

    processor = FakeProcessor()
    output = firered._infer_page(FakeModel(), processor, image_path)

    assert output == "# Parsed"
    assert processor.messages == prompt.generate_conversation(image_path)
    assert processor.messages[0]["content"][0] == {
        "type": "image", "image": str(image_path)
    }
    assert "converting PDF images to Markdown format" in prompt.OFFICIAL_PROMPT
    assert "inline formulas with,(,). For example: This is an inline formula,( E = mc^2,)\n" in (
        prompt.OFFICIAL_PROMPT
    )
    assert "For example:,[,frac{-b,pm,sqrt{b^2 - 4ac}}{2a},]\n" in prompt.OFFICIAL_PROMPT
    assert processor.decode_call == (
        [[4, 5]],
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
    )


def test_engine_loads_the_local_pinned_model_in_bfloat16(
    monkeypatch, tmp_path: Path
) -> None:
    model_calls: list[tuple[str, dict]] = []
    processor_calls: list[str] = []
    fake_model = object()
    fake_processor = object()

    class FakeModelClass:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            model_calls.append((path, kwargs))
            return fake_model

    class FakeProcessorClass:
        @classmethod
        def from_pretrained(cls, path):
            processor_calls.append(path)
            return fake_processor

    fake_bfloat16 = object()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16=fake_bfloat16))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoProcessor=FakeProcessorClass,
            Qwen3VLForConditionalGeneration=FakeModelClass,
        ),
    )
    monkeypatch.setattr(firered, "ensure_model", lambda root: tmp_path)

    assert FireRedOCRRuntimeProvider()._engine() == (fake_model, fake_processor)
    assert model_calls == [(str(tmp_path), {"dtype": fake_bfloat16, "device_map": "auto"})]
    assert processor_calls == [str(tmp_path)]


def test_model_pull_pins_the_revision_and_replaces_partial_weights(
    monkeypatch, tmp_path: Path
) -> None:
    locate = manifest.model_scan_rules(tmp_path)[
        ("document-analysis", "firered-ocr")
    ].local_path_for
    directory = model_assets.model_directory(tmp_path)
    partial = directory / "model.safetensors"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial")
    downloads: list[dict] = []
    complete = False

    def snapshot_download(**kwargs) -> None:
        assert not partial.exists()
        downloads.append(kwargs)
        if complete:
            for name, size in model_assets.FILE_SIZES.items():
                with (directory / name).open("wb") as artifact:
                    artifact.truncate(size)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download)
    )
    monkeypatch.setattr(firered, "RUNTIME", types.SimpleNamespace(models_root=tmp_path))
    provider = FireRedOCRRuntimeProvider()

    assert locate("FireRed-OCR-2B") is None
    with pytest.raises(firered.ProviderExecutionError) as failure:
        provider.download_model(model="FireRed-OCR-2B")
    assert failure.value.reason == "firered_model_incomplete"

    complete = True
    provider.download_model(model="FireRed-OCR-2B")
    provider.download_model(model="FireRed-OCR-2B")
    assert downloads == [{
        "repo_id": "FireRedTeam/FireRed-OCR",
        "revision": manifest.SUPPORTED_MODELS[0]["revision"],
        "local_dir": directory,
    }] * 2
    assert len(manifest.SUPPORTED_MODELS[0]["revision"]) == 40
    assert locate("FireRed-OCR-2B") == directory


def test_runtime_cli_and_manifest_are_canonical() -> None:
    runtime_cli = cli.build_cli()
    analyze_args = runtime_cli.parser.parse_args([
        "analyze",
        "--provider", "firered-ocr",
        "--input", "/tmp/source.pdf",
        "--output-dir", "/tmp/output",
        "--languages", "zh",
        "--languages", "en",
        "--caps", "layout=true,reading_order=true",
    ])

    assert runtime.RUNTIME.name == "document-firered-ocr"
    assert manifest.PROVIDERS[0]["provider"] == "firered-ocr"
    assert manifest.SUPPORTED_MODELS[0]["source"] == "FireRedTeam/FireRed-OCR"
    assert analyze_args.model is None
    assert analyze_args.languages == ["zh", "en"]
    assert analyze_args.device == "auto"
    assert analyze_args.caps == {"layout": True, "reading_order": True}
    assert model_selection.resolve_model(None, ()) == "FireRed-OCR-2B"
    with pytest.raises(model_selection.InvalidArgumentError, match="does not accept language hints"):
        model_selection.resolve_model(None, analyze_args.languages)
    for command in ("analyze", "doctor", "manifest", "providers", "models"):
        assert command in runtime_cli.parser.format_help()


def test_only_analysis_validates_the_device(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli, "configure_runtime_environment", lambda: None)
    status = cli.main([
        "analyze", "--provider", "firered-ocr", "--input", str(tmp_path / "missing.pdf"),
        "--output-dir", str(tmp_path), "--device", "cpu",
    ])

    assert status == 20
    assert "requires CUDA" in capsys.readouterr().err

    downloads: list[Path] = []
    monkeypatch.setattr(firered, "ensure_model", downloads.append)

    assert cli.main(["models", "pull", "--model", "FireRed-OCR-2B"]) == 0
    assert len(downloads) == 1


def test_installer_uses_current_cuda_torch_stack() -> None:
    installer = (
        ROOT / "scripts" / "install" / "install.sh"
    ).read_text(encoding="utf-8")

    config = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'tags = ["cu128"]' in config
    assert 'default = ["torch==2.8.0", "torchvision==0.23.0"]' in config
    assert "scripts/install/local/engine.sh" in installer


def test_unknown_provider_is_an_argument_error(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli, "configure_runtime_environment", lambda: None)
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    status = cli.main([
        "analyze", "--provider", "other", "--input", str(tmp_path / "missing.pdf"),
        "--output-dir", str(tmp_path),
    ])

    assert status == 20
    assert "unknown provider identity" in capsys.readouterr().err


def test_health_check_and_doctor_environment_only(monkeypatch, capsys) -> None:
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(__version__="5.0.0", Qwen3VLForConditionalGeneration=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            __version__="2.8.0+cu128",
            cuda=types.SimpleNamespace(is_available=lambda: False),
            version=types.SimpleNamespace(cuda="12.8"),
        ),
    )
    provider = FireRedOCRRuntimeProvider()
    assert provider.health_check() == (False, "CUDA is not available")
    assert provider.health_check(environment_only=True) == (
        True,
        "transformers=5.0.0, torch=2.8.0+cu128 (CUDA 12.8 build; no GPU detected)",
    )
    monkeypatch.setattr(cli, "configure_runtime_environment", lambda: None)
    assert cli.main(["doctor", "--environment-only"]) == 0
    assert "provider firered-ocr: OK" in capsys.readouterr().out

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            __version__="2.8.0",
            cuda=types.SimpleNamespace(is_available=lambda: False),
            version=types.SimpleNamespace(cuda=None),
        ),
    )
    assert cli.main(["doctor", "--environment-only"]) == 1
    assert "provider firered-ocr: MISSING" in capsys.readouterr().out