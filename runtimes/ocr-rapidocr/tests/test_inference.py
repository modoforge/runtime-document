"""Inference CLI, engine assembly, model cache, and download tests for RapidOCR."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, create_autospec

import pytest

from modoforge_ocr_rapidocr_runtime import cli, model_assets
from modoforge_ocr_rapidocr_runtime.manifest import SUPPORTED_MODELS, model_scan_rules
from modoforge_ocr_rapidocr_runtime.providers import RapidOCRRuntimeProvider
from modoforge_ocr_rapidocr_runtime.providers import rapidocr as provider_module
from modoforge_runtime_common.errors import ProviderExecutionError


@pytest.mark.parametrize("command", ["recognize", "recognize-video", "detect-video-text"])
def test_cli_forwards_only_requested_options(tmp_path: Path, monkeypatch, capsys, command: str) -> None:
    request = {
        "time_base": "1/24",
        "targets": [{"id": "frame", "pts": 0}],
        "force_detection": True,
    }
    path = (tmp_path / "input").resolve()
    path.touch()
    argv = [
        command, "--provider", "rapidocr", "--input", str(path),
        "--device", "cpu", "--text-det-box-thresh", "0",
    ]
    expected: dict[str, object] = {"input_path": path, "device": "cpu", "text_det_box_thresh": 0.0}
    if command == "detect-video-text":
        expected.update(model="PP-OCRv6-small", force_detection=True)
    else:
        argv += ["--languages", "ko", "--no-use-textline-orientation", "--return-word-box"]
        expected.update(
            model="korean_PP-OCRv5_mobile_rec",
            use_textline_orientation=False,
            return_word_box=True,
        )
    if command != "recognize":
        expected.update(
            source_stream_index=0,
            time_base="1/24",
            targets=request["targets"],
            regions=[],
        )

    method = command.replace("-", "_")
    recorded = create_autospec(getattr(RapidOCRRuntimeProvider, method), return_value={"ok": True})
    monkeypatch.setattr(RapidOCRRuntimeProvider, method, recorded)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))

    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"ok": True}
    assert captured.err == ""
    assert recorded.call_args.kwargs == expected


@pytest.mark.parametrize(
    ("options", "names", "sections", "model"),
    [
        ({"roles": ("det",)}, ["PP-OCRv6_det_tiny"], {"Det"}, "PP-OCRv6-tiny"),
        ({"roles": ("det",)}, ["PP-OCRv6_det_small"], {"Det"}, "korean_PP-OCRv5_mobile_rec"),
        ({}, ["PP-OCRv6_det_small", "korean_PP-OCRv5_rec_mobile"], {"Det", "Rec"}, "korean_PP-OCRv5_mobile_rec"),
        (
            {"use_textline_orientation": True},
            ["PP-OCRv6_det_small", model_assets.CLASSIFIER, "korean_PP-OCRv5_rec_mobile"],
            {"Det", "Cls", "Rec"},
            "korean_PP-OCRv5_mobile_rec",
        ),
        (
            {"use_textline_orientation": False},
            ["PP-OCRv6_det_small", "korean_PP-OCRv5_rec_mobile"],
            {"Det", "Rec"},
            "korean_PP-OCRv5_mobile_rec",
        ),
        (
            {"use_textline_orientation": False},
            ["PP-OCRv6_det_tiny", "PP-OCRv6_rec_tiny"],
            {"Det", "Rec"},
            "PP-OCRv6-tiny",
        ),
        (
            {},
            ["PP-OCRv6_det_medium", model_assets.CLASSIFIER, "PP-OCRv6_rec_medium"],
            {"Det", "Cls", "Rec"},
            "PP-OCRv6-medium",
        ),
    ],
)
def test_engine_prepares_only_components_for_the_requested_roles(
    monkeypatch, caplog, options: dict, names: list[str], sections: set[str], model: str,
) -> None:
    engines: list[dict] = []
    rapidocr = ModuleType("rapidocr")
    rapidocr.RapidOCR = lambda params: engines.append(params)
    prepared: list[list[str]] = []

    def ensure(_root, component_names):
        component_names = list(component_names)
        prepared.append(component_names)
        return {name: Path("/models", f"{name}.onnx") for name in component_names}

    monkeypatch.setitem(sys.modules, "rapidocr", rapidocr)
    monkeypatch.setattr(provider_module, "ensure_components", ensure)

    warns = model == "korean_PP-OCRv5_mobile_rec" and not options
    with caplog.at_level(logging.WARNING, logger=provider_module.log.name):
        provider_module._engine(model, **options)

    if warns:
        assert len(caplog.records) == 1
        assert "--no-use-textline-orientation" in caplog.records[0].getMessage()
    else:
        assert caplog.records == []
    assert prepared == [names]
    assert {key for key in engines[-1] if key.endswith(".model_path")} == {
        f"{section}.model_path" for section in sections
    }
    if "Rec" in sections:
        if "Cls" in sections:
            assert engines[-1].get("Global.use_cls") is not False
        else:
            assert engines[-1]["Global.use_cls"] is False


def _populate(directory: Path) -> None:
    directory.mkdir(parents=True)
    for name, (_, _, size) in model_assets.COMPONENTS.items():
        with (directory / f"{name}.onnx").open("wb") as artifact:
            artifact.truncate(size)


def test_missing_or_truncated_component_invalidates_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_assets, "bundled_models_directory", lambda: None)
    directory = model_assets.models_directory(tmp_path)
    _populate(directory)
    locate = model_scan_rules(tmp_path)[("ocr", "rapidocr")].local_path_for

    ids = [spec["id"] for spec in SUPPORTED_MODELS]
    for model in ids:
        rec = model_assets.pipeline_components(model)["rec"]
        assert locate(model) == directory / f"{rec}.onnx"

    (directory / "PP-OCRv6_det_tiny.onnx").unlink()
    assert locate("PP-OCRv6-tiny") is None
    assert locate("PP-OCRv6-small") is not None
    (directory / "korean_PP-OCRv5_rec_mobile.onnx").write_bytes(b"partial")
    assert locate("korean_PP-OCRv5_mobile_rec") is None
    (directory / f"{model_assets.CLASSIFIER}.onnx").unlink()
    assert all(locate(model) is None for model in ids)


def test_bundled_components_satisfy_default_model_without_cache(tmp_path: Path, monkeypatch) -> None:
    bundled = tmp_path / "site-packages" / "rapidocr" / "models"
    _populate(bundled)
    monkeypatch.setattr(model_assets, "bundled_models_directory", lambda: bundled)

    assert model_assets.installed_model(tmp_path / "models", "PP-OCRv6-small") == bundled / "PP-OCRv6_rec_small.onnx"
    assert model_assets.ensure_components(tmp_path / "models", ["PP-OCRv6_det_small"]) == {
        "PP-OCRv6_det_small": bundled / "PP-OCRv6_det_small.onnx",
    }
    assert not model_assets.models_directory(tmp_path / "models").exists()


class _Response:
    def __init__(self, chunks: list[bytes], error: Exception | None = None) -> None:
        self.chunks = chunks
        self.error = error

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def raise_for_status(self) -> None:
        if self.error is not None:
            raise self.error

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield from self.chunks


class _RequestException(Exception):
    pass


PAYLOAD = b"onnx-weights"


def _setup_fake_download(monkeypatch, response: _Response) -> Mock:
    component = {"fake": ("v", hashlib.sha256(PAYLOAD).hexdigest(), len(PAYLOAD))}
    requests_mod = ModuleType("requests")
    requests_mod.RequestException = _RequestException
    get = Mock(return_value=response)
    requests_mod.get = get

    monkeypatch.setitem(model_assets.COMPONENTS, "fake", component["fake"])
    monkeypatch.setattr(model_assets, "bundled_models_directory", lambda: None)
    monkeypatch.setitem(sys.modules, "requests", requests_mod)
    return get


def test_verified_download_is_published_atomically(tmp_path: Path, monkeypatch) -> None:
    get = _setup_fake_download(monkeypatch, _Response([PAYLOAD[:4], PAYLOAD[4:]]))
    directory = model_assets.models_directory(tmp_path)
    paths = model_assets.ensure_components(tmp_path, ["fake"])

    assert get.call_args.args[0].endswith("/v/fake.onnx")
    assert paths == {"fake": directory / "fake.onnx"}
    assert (directory / "fake.onnx").read_bytes() == PAYLOAD
    assert list(directory.glob("*.part")) == []


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (_Response([PAYLOAD[:-1] + b"X"]), "rapidocr_model_incomplete"),
        (_Response([PAYLOAD[:5]]), "rapidocr_model_incomplete"),
        (_Response([], _RequestException("offline")), "rapidocr_model_download_failed"),
    ],
)
def test_rejected_download_leaves_no_component(
    tmp_path: Path, monkeypatch, response: _Response, reason: str,
) -> None:
    get = _setup_fake_download(monkeypatch, response)
    directory = model_assets.models_directory(tmp_path)
    with pytest.raises(ProviderExecutionError) as failure:
        model_assets.ensure_components(tmp_path, ["fake"])

    assert get.call_args.args[0].endswith("/v/fake.onnx")
    assert failure.value.reason == reason
    assert list(directory.glob("*.onnx")) == []
    assert list(directory.glob("*.part")) == []
