"""Contract tests for the standalone PaddleOCR runtime."""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from modoforge_ocr_paddleocr_runtime import cli, manifest, model_selection, param
from modoforge_ocr_paddleocr_runtime.providers import paddleocr as provider_module
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_runtime_common.video_text import VideoTextAppearanceGate


def test_paddleocr_result_is_normalized_to_contract() -> None:
    payload = provider_module._normalize_result(
        [
            {
                "res": {
                    "rec_texts": ["第一行", "Second line"],
                    "rec_scores": [0.95, 0.8],
                    "rec_polys": [
                        [[1, 2], [101, 2], [101, 22], [1, 22]],
                        [[3, 30], [203, 30], [203, 52], [3, 52]],
                    ],
                    "doc_preprocessor_res": {"angle": 0},
                }
            }
        ],
        width=320,
        height=180,
        model="PP-OCRv6",
        input_path=Path("sample.png"),
    )

    assert payload["text"] == "第一行\nSecond line"
    assert payload["lines"][0]["confidence"] == 0.95
    assert payload["lines"][1]["polygon"][2] == [203.0, 52.0]
    assert payload["orientation"] == 0


def test_paddleocr_word_boxes_are_normalized_to_word_geometry() -> None:
    payload = provider_module._normalize_result(
        [{"res": {
            "rec_texts": ["hello world"],
            "rec_scores": [0.95],
            "rec_polys": [[[1, 2], [101, 2], [101, 22], [1, 22]]],
            "text_word": [["hello", "world"]],
            "text_word_boxes": [[[1, 2, 45, 22], [48, 2, 101, 22]]],
        }}],
        width=320,
        height=180,
        model="PP-OCRv6",
        input_path=Path("sample.png"),
    )

    assert payload["lines"][0]["words"] == [
        {
            "text": "hello",
            "polygon": [[1.0, 2.0], [45.0, 2.0], [45.0, 22.0], [1.0, 22.0]],
            "confidence": None,
        },
        {
            "text": "world",
            "polygon": [[48.0, 2.0], [101.0, 2.0], [101.0, 22.0], [48.0, 22.0]],
            "confidence": None,
        },
    ]


def test_paddleocr_predict_options_preserve_explicit_false() -> None:
    assert provider_module._predict_options(
        use_doc_unwarping=False,
        text_det_thresh=0.25,
        return_word_box=None,
    ) == {"use_doc_unwarping": False, "text_det_thresh": 0.25}


def test_paddleocr_video_regions_shift_line_and_word_geometry() -> None:
    class FakeImage:
        shape = (100, 200, 3)

        def __getitem__(self, key):
            return self

    class Pipeline:
        def predict(self, image, **options):
            return [{"res": {
                "rec_texts": ["hello"],
                "rec_scores": [0.95],
                "rec_polys": [[[1, 2], [41, 2], [41, 12], [1, 12]]],
                "text_word": [["hello"]],
                "text_word_boxes": [[[1, 2, 41, 12]]],
            }}]

    payload = provider_module._recognize_video_frame(
        Pipeline(),
        image=FakeImage(),
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        model="PP-OCRv6",
        input_path=Path("sample.mp4"),
        predict_options={"return_word_box": True},
    )

    assert payload["lines"][0]["polygon"][0] == [51.0, 52.0]
    assert payload["lines"][0]["words"][0]["polygon"] == [
        [51.0, 52.0], [91.0, 52.0], [91.0, 62.0], [51.0, 62.0],
    ]


def test_paddleocr_video_detection_returns_gated_boxes_without_recognition() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    class Detector:
        def predict(self, image):
            return [{"res": {
                "dt_polys": [[[1, 2], [21, 2], [21, 12], [1, 12]]],
                "dt_scores": [0.91],
            }}]

    gate = VideoTextAppearanceGate()
    payload = gate.analyze(
        image,
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        actual_pts=0,
        time_base="1/1000",
        detect_region=lambda crop: provider_module._detect_region(Detector(), image=crop),
    )

    assert payload["detections"] == [{
        "polygon": [[51.0, 52.0], [71.0, 52.0], [71.0, 62.0], [51.0, 62.0]],
        "confidence": 0.91,
    }]
    assert payload["region_appearances"][0]["detection_performed"] is True


def test_paddleocr_manifest_declares_expected_model_ids() -> None:
    model_ids = {model["id"] for model in manifest.SUPPORTED_MODELS}
    assert model_ids == {
        "PP-OCRv6",
        "PP-OCRv6_small",
        "PP-OCRv6_tiny",
        "eslav_PP-OCRv5_mobile_rec",
        "arabic_PP-OCRv5_mobile_rec",
        "cyrillic_PP-OCRv5_mobile_rec",
        "devanagari_PP-OCRv5_mobile_rec",
        "korean_PP-OCRv5_mobile_rec",
        "th_PP-OCRv5_mobile_rec",
        "el_PP-OCRv5_mobile_rec",
        "te_PP-OCRv5_mobile_rec",
        "ta_PP-OCRv5_mobile_rec",
    }


def test_recognize_cli_parses_provider_argument() -> None:
    args = cli.build_cli().parser.parse_args([
        "recognize", "--provider", "paddleocr", "--input", "/tmp/source.png", "--languages", "ar",
    ])
    assert args.provider == "paddleocr"
    assert args.model is None
    assert args.languages == ["ar"]


def test_paddleocr_video_commands_exclude_document_preprocessing_controls() -> None:
    recognize_video = {item.key for item in param.COMMANDS["recognize-video"].parameters}
    detect_video = {item.key for item in param.COMMANDS["detect-video-text"].parameters}

    assert "use-doc-orientation-classify" not in recognize_video
    assert "use-doc-unwarping" not in recognize_video
    assert "text-det-limit-type" not in param.PARAMS
    assert "text-det-limit-type" not in detect_video


def test_paddleocr_runtime_selects_model_from_languages() -> None:
    assert model_selection.resolve_model(None, ["zh-CN"]) == "PP-OCRv6"
    assert model_selection.resolve_model(None, ["ja"]) == "PP-OCRv6"
    assert model_selection.resolve_model(None, ["ko"]) == "korean_PP-OCRv5_mobile_rec"
    assert model_selection.resolve_model(None, ["ar"]) == "arabic_PP-OCRv5_mobile_rec"
    assert model_selection.resolve_model("PP-OCRv6_small", ["ja"]) == "PP-OCRv6_small"
    assert model_selection.resolve_model("PP-OCRv6_tiny", ["en"]) == "PP-OCRv6_tiny"
    for model, langs in (("PP-OCRv6", ["ar"]), ("PP-OCRv6_tiny", ["ja"])):
        with pytest.raises(InvalidArgumentError) as failure:
            model_selection.resolve_model(model, langs)
        assert failure.value.reason == "languages_unsupported"


@pytest.mark.parametrize("command", ["recognize", "recognize-video", "detect-video-text"])
def test_unknown_provider_is_an_argument_error(command: str, tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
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
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli, "resolve_device", lambda device: device)
    monkeypatch.setattr(sys, "stdin", StringIO(stdin))

    status = cli.main([
        command, "--envelope-error", "--provider", "paddleocr", "--device", "cpu", "--input", str(video),
    ])
    assert status == 20
    error = json.loads(capsys.readouterr().err)["error"]
    assert (error["type"], error["reason"]) == ("invalid_argument", reason)
