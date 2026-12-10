from __future__ import annotations

import importlib
import json
import subprocess
import sys
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_paddleocr_result_is_normalized_to_contract() -> None:
    module = importlib.import_module("modoforge_ocr_paddleocr_runtime.providers.paddleocr")
    payload = module._normalize_result(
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
    module = importlib.import_module("modoforge_ocr_paddleocr_runtime.providers.paddleocr")
    payload = module._normalize_result(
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
    module = importlib.import_module("modoforge_ocr_paddleocr_runtime.providers.paddleocr")

    assert module._predict_options(
        use_doc_unwarping=False,
        text_det_thresh=0.25,
        return_word_box=None,
    ) == {"use_doc_unwarping": False, "text_det_thresh": 0.25}


def test_paddleocr_video_regions_shift_line_and_word_geometry() -> None:
    module = importlib.import_module("modoforge_ocr_paddleocr_runtime.providers.paddleocr")

    class Image:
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

    payload = module._recognize_video_frame(
        Pipeline(),
        image=Image(),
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
    module = importlib.import_module("modoforge_ocr_paddleocr_runtime.providers.paddleocr")
    common = importlib.import_module("modoforge_runtime_common.video_text")
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    class Detector:
        def predict(self, image):
            return [{"res": {
                "dt_polys": [[[1, 2], [21, 2], [21, 12], [1, 12]]],
                "dt_scores": [0.91],
            }}]

    gate = common.VideoTextAppearanceGate()
    payload = gate.analyze(
        image,
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        actual_pts=0,
        time_base="1/1000",
        detect_region=lambda crop: module._detect_region(Detector(), image=crop),
    )

    assert payload["detections"] == [{
        "polygon": [[51.0, 52.0], [71.0, 52.0], [71.0, 62.0], [51.0, 62.0]],
        "confidence": 0.91,
    }]
    assert payload["region_appearances"][0]["detection_performed"] is True


def test_paddleocr_manifest_excludes_generic_v5() -> None:
    manifest = importlib.import_module("modoforge_ocr_paddleocr_runtime.manifest")

    model_ids = {model["id"] for model in manifest.SUPPORTED_MODELS}
    assert "PP-OCRv5" not in model_ids
    assert "en_PP-OCRv5_mobile_rec" not in model_ids
    assert "latin_PP-OCRv5_mobile_rec" not in model_ids
    assert "arabic_PP-OCRv5_mobile_rec" in model_ids


def test_recognize_cli_parses_provider_argument() -> None:
    cli = importlib.import_module("modoforge_ocr_paddleocr_runtime.cli")

    args = cli.build_cli().parser.parse_args(
        [
            "recognize",
            "--provider",
            "paddleocr",
            "--input",
            "/tmp/source.png",
            "--languages",
            "ar",
        ]
    )

    assert args.provider == "paddleocr"
    assert args.model is None
    assert args.languages == ["ar"]


def test_paddleocr_video_commands_exclude_document_preprocessing_controls() -> None:
    param = importlib.import_module("modoforge_ocr_paddleocr_runtime.param")
    recognize_video = {item.key for item in param.COMMANDS["recognize-video"].parameters}
    detect_video = {item.key for item in param.COMMANDS["detect-video-text"].parameters}

    assert "use-doc-orientation-classify" not in recognize_video
    assert "use-doc-unwarping" not in recognize_video
    assert "text-det-limit-type" not in param.PARAMS
    assert "text-det-limit-type" not in detect_video


def test_video_request_rejects_non_boolean_force_detection(monkeypatch) -> None:
    command = importlib.import_module("modoforge_ocr_paddleocr_runtime.commands.recognize_video")
    errors = importlib.import_module("modoforge_runtime_common.errors")
    request = {
        "time_base": "1/1000",
        "targets": [{"id": "target-1", "pts": 1500}],
        "regions": [],
        "force_detection": "true",
    }
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(request)))

    with pytest.raises(errors.InvalidArgumentError, match="must be boolean"):
        command._read_request()


def test_paddleocr_runtime_selects_model_from_languages() -> None:
    selection = importlib.import_module("modoforge_ocr_paddleocr_runtime.model_selection")

    assert selection.resolve_model(None, ["zh-CN"]) == "PP-OCRv6"
    assert selection.resolve_model(None, ["ar"]) == "arabic_PP-OCRv5_mobile_rec"
    errors = importlib.import_module("modoforge_runtime_common.errors")
    with pytest.raises(errors.InvalidArgumentError) as failure:
        selection.resolve_model("PP-OCRv6", ["ar"])
    assert failure.value.reason == "languages_unsupported"


def test_video_target_selection_uses_nearest_irregular_timing_frame() -> None:
    module = importlib.import_module("modoforge_runtime_common.video")
    frames = [
        SimpleNamespace(pts=0, time_base=Fraction(1, 1000)),
        SimpleNamespace(pts=400, time_base=Fraction(1, 1000)),
        SimpleNamespace(pts=1100, time_base=Fraction(1, 1000)),
    ]
    targets = [
        {"id": "a", "pts": 100},
        {"id": "b", "pts": 250},
        {"id": "c", "pts": 900},
        {"id": "d", "pts": 1500},
    ]

    selected = list(
        module.select_target_frames(
            frames,
            targets=targets,
            request_time_base=Fraction(1, 1000),
        )
    )

    assert [(target["id"], actual_pts, frame_index) for target, _, actual_pts, frame_index in selected] == [
        ("a", 0, 0),
        ("b", 400, 1),
        ("c", 1100, 2),
        ("d", 1100, 2),
    ]


def test_sparse_video_targets_seek_between_dense_windows() -> None:
    module = importlib.import_module("modoforge_runtime_common.video")
    stream = SimpleNamespace(time_base=Fraction(1, 1000))

    class Container:
        def __init__(self) -> None:
            self.seek_calls = []
            self.decode_calls = 0

        def seek(self, offset, *, stream, backward):
            self.seek_calls.append((offset, stream, backward))

        def decode(self, stream):
            frames = (
                [SimpleNamespace(pts=0, time_base=stream.time_base), SimpleNamespace(pts=1000, time_base=stream.time_base)]
                if self.decode_calls == 0
                else [SimpleNamespace(pts=9000, time_base=stream.time_base), SimpleNamespace(pts=10000, time_base=stream.time_base)]
            )
            self.decode_calls += 1
            return iter(frames)

    container = Container()
    selected = list(module.iter_target_frames(
        container,
        stream,
        targets=[{"id": "a", "pts": 0}, {"id": "b", "pts": 1000}, {"id": "c", "pts": 10000}],
        request_time_base=Fraction(1, 1000),
    ))

    assert [target["id"] for target, *_ in selected] == ["a", "b", "c"]
    assert container.seek_calls == [(10000, stream, True)]


@pytest.mark.parametrize("command", ["recognize", "recognize-video", "detect-video-text"])
def test_unknown_provider_is_an_argument_error(command, tmp_path: Path, capsys, monkeypatch) -> None:
    cli = importlib.import_module("modoforge_ocr_paddleocr_runtime.cli")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cli, "configure_runtime_environment", lambda: None)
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
])
def test_video_cli_invalid_request(command, stdin, reason, tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "sample.mp4"
    video.touch()
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_ocr_paddleocr_runtime", command, "--envelope-error",
         "--provider", "paddleocr", "--device", "cpu", "--input", str(video)],
        input=stdin, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 20, result.stderr
    error = json.loads(result.stderr)["error"]
    assert (error["type"], error["reason"]) == ("invalid_argument", reason)
