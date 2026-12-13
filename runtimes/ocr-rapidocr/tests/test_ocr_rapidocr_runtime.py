"""Contract tests for the standalone RapidOCR runtime."""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langcodes import Language

from modoforge_ocr_rapidocr_runtime import cli, manifest, model_selection, param, providers
from modoforge_ocr_rapidocr_runtime.providers import rapidocr as provider_module
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.video_text import VideoTextAppearanceGate


def test_runtime_declaration_and_cli_parameters() -> None:
    assert RUNTIME.name == "ocr-rapidocr"
    assert RUNTIME.provider_metadata("ocr", "rapidocr")["default_model"] == "PP-OCRv6-small"
    parser = cli.build_cli().parser

    args = parser.parse_args([
        "recognize", "--provider", "rapidocr", "--input", "/tmp/source.png",
        "--languages", "zh-CN", "--languages", "en",
    ])
    assert args.model is None
    assert args.languages == ["zh-CN", "en"]
    assert args.device == "auto"

    video_args = parser.parse_args([
        "recognize-video", "--provider", "rapidocr", "--input", "/tmp/source.mp4",
        "--source-stream-index", "2",
    ])
    assert video_args.source_stream_index == 2

    detection_args = parser.parse_args([
        "detect-video-text", "--provider", "rapidocr", "--input", "/tmp/source.mp4",
        "--source-stream-index", "2", "--model", "PP-OCRv6-tiny",
    ])
    assert detection_args.model == "PP-OCRv6-tiny"

    features = RUNTIME.provider_metadata("ocr", "rapidocr")["features"]
    assert "video" in features["capabilities"]
    assert "video_detection" in features["capabilities"]
    assert features["language_hints"] == "multiple"


@pytest.mark.parametrize("available", [True, False])
def test_doctor_checks_pyav_without_external_tools(monkeypatch, capsys, available: bool) -> None:
    monkeypatch.setattr(cli.doctor, "OCR_PROVIDER", SimpleNamespace(health_check=lambda: (True, "ready")))
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(__version__="16.1.0") if available else None)

    assert cli.main(["doctor", "--environment-only"]) == (0 if available else 1)
    output = capsys.readouterr().out
    assert ("PyAV: OK (av=16.1.0)" if available else "PyAV: MISSING") in output
    assert "provider rapidocr: OK" in output
    assert "ffmpeg" not in output
    assert "ffprobe" not in output


def test_rapidocr_runtime_selects_model_from_languages() -> None:
    assert model_selection.resolve_model(None, ["zh-CN", "en"]) == "PP-OCRv6-small"
    assert model_selection.resolve_model(None, ["fil", "sr-Latn"]) == "PP-OCRv6-small"
    assert model_selection.resolve_model(None, ["tl"]) == "PP-OCRv6-small"
    assert model_selection.resolve_model(None, ["ko"]) == "korean_PP-OCRv5_mobile_rec"
    assert model_selection.resolve_model(None, ["ru"]) == "eslav_PP-OCRv5_mobile_rec"
    assert model_selection.resolve_model("PP-OCRv6-tiny", ["zh-CN", "en"]) == "PP-OCRv6-tiny"
    assert model_selection.resolve_model("PP-OCRv6-medium", ["ja"]) == "PP-OCRv6-medium"
    for model, languages in (("PP-OCRv6-tiny", ["ja"]), ("PP-OCRv6-small", ["ko"])):
        with pytest.raises(InvalidArgumentError) as failure:
            model_selection.resolve_model(model, languages)
        assert failure.value.reason == "languages_unsupported"
    with pytest.raises(InvalidArgumentError, match="no RapidOCR model"):
        model_selection.resolve_model(None, ["ar"])


def test_rapidocr_manifest_uses_complete_canonical_bcp47_languages() -> None:
    by_id = {model["id"]: model for model in manifest.SUPPORTED_MODELS}
    small = tuple(by_id["PP-OCRv6-small"]["supported_languages"])
    tiny = tuple(by_id["PP-OCRv6-tiny"]["supported_languages"])

    assert len(small) == len(set(small)) == 50
    assert len(tiny) == len(set(tiny)) == 49
    assert set(small) - set(tiny) == {"ja"}
    assert {"zh-Hans", "zh-Hant", "az-Latn", "ku-Latn", "sr-Latn", "uz-Latn"} <= set(small)
    assert all(Language.get(language).to_tag() == language for language in small)


def test_rapidocr_result_is_normalized_to_contract() -> None:
    result = SimpleNamespace(
        boxes=[[[1, 2], [101, 2], [101, 22], [1, 22]]],
        txts=["测试 OCR"],
        scores=[0.97],
        word_results=(None,),
    )

    payload = provider_module._normalize_result(
        result,
        width=320,
        height=180,
        model="PP-OCRv6-small",
        input_path=Path("sample.png"),
    )

    assert payload["text"] == "测试 OCR"
    assert payload["lines"][0]["confidence"] == 0.97
    assert payload["lines"][0]["polygon"][2] == [101.0, 22.0]
    assert payload["lines"][0]["words"] == []
    assert payload["orientation"] is None


def test_rapidocr_advanced_options_map_to_upstream_contract(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))

    assert provider_module._engine_params(
        model_paths={"det": tmp_path / "det.onnx", "rec": tmp_path / "rec.onnx"},
        use_textline_orientation=False,
        text_det_limit_side_len=960,
        text_det_thresh=0.2,
    ) == {
        "Global.model_root_dir": str(provider_module.models_directory(tmp_path / RUNTIME.model_domain)),
        "Global.use_cls": False,
        "Det.model_path": str(tmp_path / "det.onnx"),
        "Rec.model_path": str(tmp_path / "rec.onnx"),
        "Det.limit_side_len": 960,
        "Det.thresh": 0.2,
    }
    assert provider_module._call_options(
        text_det_box_thresh=0.6,
        text_det_unclip_ratio=1.7,
        text_rec_score_thresh=0.7,
        return_word_box=True,
    ) == {
        "box_thresh": 0.6,
        "unclip_ratio": 1.7,
        "text_score": 0.7,
        "return_word_box": True,
    }


def test_rapidocr_runtime_exposes_only_actionable_advanced_parameters() -> None:
    assert set(param.ADVANCED_PARAMETERS) == {
        "use-textline-orientation", "text-det-limit-side-len", "text-det-thresh",
        "text-det-box-thresh", "text-det-unclip-ratio", "text-rec-score-thresh",
        "return-word-box",
    }


def test_rapidocr_word_results_are_normalized_to_word_geometry() -> None:
    result = SimpleNamespace(
        boxes=[[[1, 2], [101, 2], [101, 22], [1, 22]]],
        txts=["hello world"],
        scores=[0.97],
        word_results=[(
            ("hello", 0.96, [[1, 2], [45, 2], [45, 22], [1, 22]]),
            ("world", 0.94, [[48, 2], [101, 2], [101, 22], [48, 22]]),
        )],
    )

    payload = provider_module._normalize_result(
        result,
        width=320,
        height=180,
        model="PP-OCRv6-small",
        input_path=Path("sample.png"),
    )

    assert payload["lines"][0]["words"][1] == {
        "text": "world",
        "polygon": [[48.0, 2.0], [101.0, 2.0], [101.0, 22.0], [48.0, 22.0]],
        "confidence": 0.94,
    }


def test_video_frame_regions_shift_geometry_to_full_frame() -> None:
    class FakeImage:
        shape = (100, 200, 3)

        def __getitem__(self, key):
            return self

    result = SimpleNamespace(
        boxes=[[[1, 2], [21, 2], [21, 12], [1, 12]]],
        txts=["logo"],
        scores=[0.9],
    )

    payload = provider_module._recognize_video_frame(
        lambda _image: result,
        image=FakeImage(),
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        model="PP-OCRv6-small",
        input_path=Path("sample.mp4"),
    )

    assert payload["image_width"] == 200
    assert payload["image_height"] == 100
    assert payload["lines"][0]["polygon"] == [
        [51.0, 52.0], [71.0, 52.0], [71.0, 62.0], [51.0, 62.0],
    ]


def test_video_detection_returns_boxes_without_recognition() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    calls: list[dict] = []

    def engine(_image, **options):
        calls.append(options)
        return SimpleNamespace(
            boxes=[[[1, 2], [21, 2], [21, 12], [1, 12]]],
            scores=[0.91],
        )

    gate = VideoTextAppearanceGate()
    payload = gate.analyze(
        image,
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        actual_pts=0,
        time_base="1/1000",
        detect_region=lambda crop: provider_module._detect_region(
            engine,
            image=crop,
            call_options={"box_thresh": 0.6},
        ),
    )

    assert calls == [{
        "box_thresh": 0.6,
        "use_det": True,
        "use_cls": False,
        "use_rec": False,
    }]
    assert payload["image_width"] == 200
    assert payload["image_height"] == 100
    assert payload["detections"] == [{
        "polygon": [[51.0, 52.0], [71.0, 52.0], [71.0, 62.0], [51.0, 62.0]],
        "confidence": 0.91,
    }]
    assert payload["region_appearances"][0]["detection_performed"] is True


@pytest.mark.parametrize(("arguments", "expected"), [
    (["pull", "--model", "PP-OCRv6-small"], "PP-OCRv6-small"),
    (["pull", "--model", "PP-OCRv6-tiny"], "PP-OCRv6-tiny"),
    (["prefetch"], "PP-OCRv6-small"),
])
def test_model_commands_download_selected_model(arguments: list[str], expected: str, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(providers.OCR_PROVIDER, "download_model", lambda *, model: calls.append(model))

    assert cli.main(["models", *arguments]) == 0
    assert calls == [expected]


@pytest.mark.parametrize("command", ["recognize", "recognize-video", "detect-video-text"])
def test_unknown_provider_is_an_argument_error(command: str, tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    status = cli.main([command, "--provider", "other", "--input", str(tmp_path / "missing")])

    assert status == 20
    assert "unknown provider identity" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["recognize-video", "detect-video-text"])
@pytest.mark.parametrize(("stdin", "reason"), [
    ("{", "request_invalid"),
    ("[]", "request_invalid"),
    ('{"time_base":"0"}', "time_base_invalid"),
    ('{"time_base":"1","targets":[]}', "targets_invalid"),
    ('{"time_base":"1","targets":[{"id":"a","pts":1}],"regions":[{}]}', "regions_invalid"),
    ('{"time_base":"1","targets":[{"id":"a","pts":1}],"force_detection":1}', "force_detection_invalid"),
    ('{"time_base":"1","targets":[{"id":"a","pts":1}],"force_detection":"true"}', "force_detection_invalid"),
])
def test_video_cli_invalid_request(command: str, stdin: str, reason: str, tmp_path: Path, capsys, monkeypatch) -> None:
    video = tmp_path / "sample.mp4"
    video.touch()
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    monkeypatch.setattr(sys, "stdin", StringIO(stdin))

    status = cli.main([
        command, "--envelope-error", "--provider", "rapidocr", "--device", "cpu", "--input", str(video),
    ])
    assert status == 20
    error = json.loads(capsys.readouterr().err)["error"]
    assert (error["type"], error["reason"]) == ("invalid_argument", reason)
