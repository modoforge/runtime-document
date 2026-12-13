"""Contract tests for the standalone MinerU document runtime."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from modoforge_document_mineru_runtime import (
    cli,
    device,
    host,
    manifest,
    model_assets,
    model_selection,
    runtime,
)
from modoforge_document_mineru_runtime.providers import mineru as mineru_provider
from modoforge_document_mineru_runtime.providers import normalize
from modoforge_document_mineru_runtime.providers.mineru import MinerURuntimeProvider
from modoforge_runtime_common import model_scan
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError

ROOT = Path(__file__).resolve().parents[1]
KIT = "/runtime/bin/mineru-kit"

TORCH_INSTALL = frozenset(device.TORCH_MODULES)
VLLM_INSTALL = TORCH_INSTALL | {"vllm"}
ONNX_INSTALL = frozenset()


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


def install(
    monkeypatch, modules: frozenset[str], *, system: str = "Linux", machine: str = "x86_64",
    cuda_devices: int = 0,
) -> None:
    """Pretend the runtime is installed with these modules on this host."""
    monkeypatch.setattr(device, "_installed", lambda name: name in modules)
    monkeypatch.setattr(device.platform, "system", lambda: system)
    monkeypatch.setattr(device.platform, "machine", lambda: machine)
    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_devices > 0,
        device_count=lambda: cuda_devices,
    )
    _install_module_tree(monkeypatch, "torch", cuda=cuda)


def fake_mineru_models(monkeypatch, root: Path, ready: set[str]) -> None:
    """Replace MinerU's model registry; ``ready`` names the repositories that are complete."""
    base = model_assets.models_directory(root)

    class Repo:
        def __init__(self, name: str) -> None:
            self.name = name

        def local_dir(self) -> Path:
            return base / self.name

    def model_repos_for_tier(tier: str, *, small_backend: str, vlm_engine: str):
        repos = (Repo(f"small-{small_backend}"),)
        return repos + (Repo(f"vlm-{vlm_engine}"),) if tier == "standard" else repos

    _install_module_tree(monkeypatch, "mineru.model.registry", model_repos_for_tier=model_repos_for_tier)
    _install_module_tree(
        monkeypatch,
        "mineru.model.download",
        verify_model_repo=lambda repo: types.SimpleNamespace(ready=repo.name in ready),
    )


def test_environment_ignores_inherited_mineru_settings(tmp_path: Path, monkeypatch) -> None:
    install(monkeypatch, TORCH_INSTALL)
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("MINERU_CONFIG", "/missing/config.yaml")
    monkeypatch.setenv("MINERU_MODEL_SOURCE", "huggingface")
    monkeypatch.setenv("MINERU_MODEL_BASE_DIR", "/elsewhere")
    monkeypatch.setenv("MINERU_MODEL_VLM_SERVER_URL", "http://remote:30000")

    runtime.configure_runtime_environment()
    models_root = runtime.RUNTIME.models_root
    assert "MINERU_CONFIG" not in os.environ
    assert "MINERU_MODEL_SOURCE" not in os.environ
    assert os.environ["MINERU_HOME"] == str(models_root)
    assert os.environ["MINERU_MODEL_BASE_DIR"] == str(models_root / "models")
    assert os.environ["MINERU_MODEL_VLM_SERVER_URL"] == ""
    assert os.environ["MINERU_MODEL_SMALL_BACKEND"] == "torch"
    assert os.environ["MINERU_MODEL_VLM_ENGINE"] == "llama-cpp"


@pytest.mark.parametrize(
    ("modules", "backends"),
    (
        (ONNX_INSTALL, ("onnx", "llama-cpp")),
        (TORCH_INSTALL - {"accelerate"}, ("onnx", "llama-cpp")),
        (TORCH_INSTALL, ("torch", "llama-cpp")),
        (VLLM_INSTALL, ("torch", "vllm")),
    ),
)
def test_backends_follow_installed_packages(monkeypatch, modules, backends) -> None:
    install(monkeypatch, modules)
    assert (device.small_backend(), device.vlm_engine()) == backends


@pytest.mark.parametrize(
    ("modules", "host_options", "requested", "expected"),
    (
        (VLLM_INSTALL, {"cuda_devices": 2}, "auto", "cuda"),
        (VLLM_INSTALL, {"cuda_devices": 2}, "cuda:1", "cuda:1"),
        (VLLM_INSTALL, {"cuda_devices": 2}, "cuda:2", "device_unavailable"),
        (VLLM_INSTALL, {"cuda_devices": 2}, "cpu", "device_unavailable"),
        (VLLM_INSTALL, {}, "auto", "device_unavailable"),
        (TORCH_INSTALL, {"cuda_devices": 1}, "cuda", "cuda"),
        (TORCH_INSTALL, {"cuda_devices": 1}, "cuda:0", "unsupported_device"),
        (TORCH_INSTALL, {}, "auto", "cpu"),
        (ONNX_INSTALL, {"cuda_devices": 1}, "auto", "cpu"),
        (ONNX_INSTALL, {"cuda_devices": 1}, "cuda", "device_unavailable"),
        (TORCH_INSTALL, {"system": "Darwin", "machine": "arm64"}, "auto", "mps"),
        (TORCH_INSTALL, {"system": "Darwin", "machine": "arm64"}, "cpu", "device_unavailable"),
        (TORCH_INSTALL, {}, "mps", "device_unavailable"),
        (TORCH_INSTALL, {}, "gpu", "unsupported_device"),
        (TORCH_INSTALL, {}, "mps:0", "unsupported_device"),
    ),
)
def test_device_must_be_usable_by_the_installed_backends(
    monkeypatch, modules, host_options, requested, expected,
) -> None:
    install(monkeypatch, modules, **host_options)

    if expected in {"device_unavailable", "unsupported_device"}:
        with pytest.raises(InvalidArgumentError) as error:
            device.resolve_device(requested)
        assert error.value.reason == expected
    else:
        assert device.resolve_device(requested) == expected


def test_subprocess_environment_selects_the_device(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    cpu_env = device.subprocess_environment("cpu")
    assert cpu_env["MINERU_DEVICE_MODE"] == "cpu"
    assert cpu_env["MINERU_MODEL_ONNX_DEVICE"] == "cpu"
    assert cpu_env["MINERU_LLAMA_CPP_BACKEND"] == "cpu"
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""

    mps_env = device.subprocess_environment("mps")
    assert mps_env["MINERU_DEVICE_MODE"] == "mps"
    assert mps_env["CUDA_VISIBLE_DEVICES"] == "3"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert device.subprocess_environment("cuda:1")["CUDA_VISIBLE_DEVICES"] == "3"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert device.subprocess_environment("cuda:1")["CUDA_VISIBLE_DEVICES"] == "1"


def test_only_analysis_resolves_the_device(tmp_path: Path, capsys, monkeypatch) -> None:
    install(monkeypatch, VLLM_INSTALL)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF")

    status = cli.main([
        "analyze", "--envelope-error", "--provider", "mineru", "--input", str(source),
        "--output-dir", str(tmp_path), "--device", "cuda",
    ])
    assert status == 20
    error = json.loads(capsys.readouterr().err)["error"]
    assert (error["type"], error["reason"]) == ("invalid_argument", "device_unavailable")

    downloads: list[str] = []
    monkeypatch.setattr(mineru_provider, "ensure_models", lambda _root, model: downloads.append(model))
    assert cli.main(["models", "pull", "--model", "standard"]) == 0
    assert downloads == ["standard"]


def test_model_resolution_rejects_language_hints() -> None:
    assert model_selection.resolve_model(None, ()) == "standard"
    assert model_selection.resolve_model("flash", ()) == "flash"
    with pytest.raises(InvalidArgumentError) as error:
        model_selection.resolve_model("standard", ("en",))
    assert error.value.reason == "languages_unsupported"


def test_model_scan_reports_tiers_by_the_repositories_they_share(tmp_path: Path, monkeypatch) -> None:
    install(monkeypatch, TORCH_INSTALL)
    ready = {"small-torch", "vlm-llama-cpp"}
    fake_mineru_models(monkeypatch, tmp_path, ready)
    models = tmp_path / "models"
    for repo in ready:
        (models / repo).mkdir(parents=True)
        (models / repo / "weights").write_bytes(b"weights")
    rule = manifest.model_scan_rules(tmp_path)[("document-analysis", "mineru")]
    tiers = ("flash", "basic", "standard", "advanced")

    def scan() -> dict[str, Path]:
        return model_scan.scan_runtime_models(rule, tiers).validated_paths

    assert scan() == {
        "flash": models,
        "basic": models,
        "standard": models / "vlm-llama-cpp",
        "advanced": models / "vlm-llama-cpp",
    }
    ready.remove("vlm-llama-cpp")
    assert scan() == {"flash": models, "basic": models}
    ready.clear()
    assert scan() == {}


def test_only_incomplete_repositories_are_downloaded(tmp_path: Path, monkeypatch) -> None:
    install(monkeypatch, VLLM_INSTALL)
    ready = {"small-torch"}
    fake_mineru_models(monkeypatch, tmp_path, ready)
    monkeypatch.setattr(model_assets, "require_mineru_kit", lambda: KIT)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        assert kwargs["stdout"] is sys.stderr
        calls.append(command)
        if command[-1] == "modelscope":
            ready.add(command[3])
        return subprocess.CompletedProcess(command, 0 if command[3] in ready else 1)

    monkeypatch.setattr(model_assets.subprocess, "run", fake_run)

    model_assets.ensure_models(tmp_path, "advanced")
    model_assets.ensure_models(tmp_path, "advanced")

    download = [KIT, "models", "download", "vlm-vllm", "--source"]
    assert calls == [[*download, "auto"], [*download, "modelscope"]]


def test_repository_completed_while_waiting_for_the_lock_is_not_downloaded(
    tmp_path: Path, monkeypatch,
) -> None:
    install(monkeypatch, ONNX_INSTALL)
    ready: set[str] = set()
    fake_mineru_models(monkeypatch, tmp_path, ready)
    monkeypatch.setattr(model_assets, "require_mineru_kit", lambda: KIT)

    class OtherProcessFinishes:
        def __init__(self, path: Path) -> None:
            assert path == tmp_path / ".small-onnx.lock"

        def __enter__(self) -> None:
            ready.add("small-onnx")

        def __exit__(self, *_error) -> None:
            pass

    _install_module_tree(monkeypatch, "filelock", FileLock=OtherProcessFinishes)
    monkeypatch.setattr(
        model_assets.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("downloaded"),
    )

    model_assets.ensure_models(tmp_path, "basic")


def test_failed_model_download_is_reported(tmp_path: Path, monkeypatch) -> None:
    install(monkeypatch, ONNX_INSTALL)
    fake_mineru_models(monkeypatch, tmp_path, set())
    monkeypatch.setattr(model_assets, "require_mineru_kit", lambda: KIT)
    monkeypatch.setattr(
        model_assets.subprocess, "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 1),
    )

    with pytest.raises(ProviderExecutionError) as error:
        model_assets.ensure_models(tmp_path, "basic")
    assert error.value.reason == "mineru_model_download_failed"


CONTENT_LIST = [
    {"type": "header", "text": "Report", "bbox": [10, 5, 300, 20], "page_idx": 0},
    {"type": "text", "text": "Overview", "text_level": 1, "bbox": [10, 30, 300, 60], "page_idx": 0},
    {
        "type": "table", "img_path": "images/table.jpg", "table_caption": ["Totals"],
        "table_footnote": [], "table_body": "<table><tr><td>42</td></tr></table>",
        "bbox": [10, 70, 900, 300], "page_idx": 0,
    },
    {
        "type": "image", "img_path": "images/figure.jpg", "image_caption": ["Figure 1"],
        "image_footnote": [], "content": "A red circle.", "bbox": [10, 310, 400, 600],
        "page_idx": 0,
    },
    {
        "type": "equation", "img_path": "images/formula.jpg", "text": "x^2",
        "text_format": "latex", "page_idx": 1,
    },
    {"type": "index", "list_items": ["- Overview", "    - Totals"], "page_idx": 1},
    {
        "type": "chart", "img_path": "images/chart.jpg", "content": "<table></table>",
        "chart_caption": ["Sales"], "chart_footnote": [], "page_idx": 1,
    },
]


def test_content_list_normalization_keeps_text_of_every_block_type(tmp_path: Path) -> None:
    payload = normalize.normalize_content_list(
        CONTENT_LIST,
        source_path=tmp_path / "sample.pdf",
        model="advanced",
        markdown="# Overview",
        artifacts=[],
        raw_files={},
    )

    first, second = payload["pages"]
    assert (first["width"], first["height"], first["unit"]) == (1000, 1000, "normalized")
    assert [block["text"] for block in first["blocks"]] == [
        "Report", "Overview", "Totals", "Figure 1\nA red circle.",
    ]
    assert [block["text"] for block in second["blocks"]] == [
        "x^2", "- Overview\n    - Totals", "Sales\n<table></table>",
    ]
    assert first["blocks"][0]["polygon"] == [[10, 5], [300, 5], [300, 20], [10, 20]]
    assert first["blocks"][1]["metadata"] == {"text_level": 1}
    assert first["blocks"][2]["html"] == "<table><tr><td>42</td></tr></table>"
    assert second["blocks"][0]["latex"] == "x^2"
    assert second["blocks"][0]["polygon"] is None
    assert second["blocks"][1]["id"] == "page-1-block-5"
    assert payload["html"] == "<table><tr><td>42</td></tr></table>"
    assert (payload["model"], payload["markdown"]) == ("advanced", "# Overview")


@pytest.fixture
def parsing(tmp_path: Path, monkeypatch):
    """Stub MinerU so that parsing writes a result archive; return recorded calls."""
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    calls = types.SimpleNamespace(
        commands=[], environments=[], prepared=[], members={
            "markdown.md": "# Overview",
            "middle_json.json": json.dumps({"pages": []}),
            "structured_content.json": "{}",
            "images/figure.jpg": "jpeg",
        },
    )

    def fake_run(command, **kwargs):
        calls.commands.append(command)
        calls.environments.append(kwargs["env"])
        output = Path(command[command.index("-o") + 1])
        with zipfile.ZipFile(output / f"{Path(command[2]).stem}.zip", "w") as bundle:
            for name, content in calls.members.items():
                bundle.writestr(name, content)
        return subprocess.CompletedProcess(command, 0, stdout="Parsed 1 input(s).\n", stderr="log")

    _install_module_tree(
        monkeypatch,
        "mineru.parser",
        ParseResult=types.SimpleNamespace(from_dict=lambda middle: types.SimpleNamespace(middle_json=middle)),
    )
    _install_module_tree(
        monkeypatch,
        "mineru.render",
        RenderFormat=types.SimpleNamespace(CONTENT_LIST="content_list"),
        render=lambda _middle, _format: CONTENT_LIST,
    )
    monkeypatch.setattr(mineru_provider, "require_mineru_kit", lambda: KIT)
    monkeypatch.setattr(mineru_provider, "ensure_models", lambda _root, tier: calls.prepared.append(tier))
    monkeypatch.setattr(mineru_provider.subprocess, "run", fake_run)
    return calls


def analyze(tmp_path: Path, name: str, *, model: str = "standard", mode: str = "auto"):
    source = tmp_path / name
    source.write_bytes(b"document")
    return MinerURuntimeProvider().analyze(
        input_path=source, output_dir=tmp_path / "output", model=model, device="cpu", mode=mode,
    )


def test_pdf_is_parsed_offline_with_the_requested_tier(tmp_path: Path, parsing) -> None:
    payload = analyze(tmp_path, "paper.pdf", model="advanced", mode="ocr")

    artifact_dir = tmp_path / "output" / "mineru" / "paper"
    assert parsing.prepared == ["advanced"]
    assert parsing.commands == [[
        KIT, "parse", str(tmp_path / "paper.pdf"), "-o", str(artifact_dir),
        "--format", "zip", "--tier", "advanced", "--ocr-mode", "ocr",
    ]]
    assert parsing.environments[0]["MINERU_MODEL_SOURCE"] == "local"
    assert parsing.environments[0]["MINERU_DEVICE_MODE"] == "cpu"
    assert payload["model"] == "advanced"
    assert payload["markdown"] == "# Overview"
    assert payload["raw"] == {
        "content_list": CONTENT_LIST, "middle": {"pages": []},
        "stdout": "Parsed 1 input(s).\n", "stderr": "log",
    }
    assert {(artifact["kind"], artifact["media_type"]) for artifact in payload["artifacts"]} == {
        ("markdown", "text/markdown"), ("middle", "application/json"),
        ("structured-content", "application/json"), ("content-list", "application/json"),
        ("image", "image/jpeg"),
    }
    assert all(Path(artifact["path"]).is_file() for artifact in payload["artifacts"])
    assert json.loads((artifact_dir / "content_list.json").read_text(encoding="utf-8")) == CONTENT_LIST
    assert not (artifact_dir / "paper.zip").exists()


def test_office_documents_use_the_flash_tier_without_models(tmp_path: Path, parsing) -> None:
    payload = analyze(tmp_path, "slides.PPTX", model="advanced", mode="ocr")

    assert parsing.prepared == []
    assert parsing.commands[0][-2:] == ["--format", "zip"]
    assert payload["model"] == "flash"


def test_undeclared_input_formats_are_rejected(tmp_path: Path, parsing) -> None:
    with pytest.raises(InvalidArgumentError) as error:
        analyze(tmp_path, "scan.tiff")

    assert error.value.reason == "unsupported_input_format"
    assert parsing.commands == []


@pytest.mark.usefixtures("parsing")
def test_failed_parse_reports_the_end_of_the_mineru_log(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        mineru_provider.subprocess, "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="progress\nError: page limit exceeded\n",
        ),
    )

    with pytest.raises(ProviderExecutionError, match="Error: page limit exceeded") as error:
        analyze(tmp_path, "paper.pdf")

    assert error.value.reason == "mineru_analysis_failed"


def test_host_check_names_missing_cpu_features() -> None:
    cpuinfo = "processor\t: 0\nflags\t\t: fpu sse4_2 avx fma f16c\n"
    assert host.missing_cpu_features(cpuinfo) == ["avx2", "bmi2"]
    assert host.missing_cpu_features(cpuinfo.replace("avx fma", "avx avx2 bmi2 fma")) == []


@pytest.fixture(scope="module")
def cuda_build_problems():
    return runpy.run_path(str(ROOT / "scripts/install/deps/cuda_build.py"))["build_problems"]


@pytest.mark.parametrize(
    ("tag", "torch_label", "vllm_version", "accepted"),
    (
        ("cu129", "+cu129", "0.30.0+cu129", True),
        ("cu130", "+cu130", "0.30.0", True),
        ("cu129", "+cu130", "0.30.0+cu129", False),
        ("cu129", "", "0.30.0+cu129", False),
        ("cu129", "+cu129", "0.30.0", False),
        ("cu130", "+cu130", "0.30.0+cu129", False),
    ),
)
def test_cuda_build_check_requires_matching_torch_and_vllm_wheels(
    cuda_build_problems, tag: str, torch_label: str, vllm_version: str, accepted: bool,
) -> None:
    versions = {
        "torch": f"2.13.0{torch_label}",
        "torchvision": f"0.28.0+{tag}",
        "torchaudio": f"2.11.0+{tag}",
        "vllm": vllm_version,
    }
    assert (cuda_build_problems(tag, versions) == []) is accepted


def test_unknown_provider_is_an_argument_error(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    status = cli.main([
        "analyze", "--provider", "other", "--input", str(tmp_path / "missing.pdf"),
        "--output-dir", str(tmp_path),
    ])

    assert status == 20
    assert "unknown provider identity" in capsys.readouterr().err
