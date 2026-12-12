from __future__ import annotations

import importlib
import json
import subprocess
import sys
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from langcodes import Language


def test_runtime_declaration_and_cli_parameters() -> None:
    runtime = importlib.import_module("modoforge_ocr_rapidocr_runtime.runtime").RUNTIME
    cli = importlib.import_module("modoforge_ocr_rapidocr_runtime.cli")

    assert runtime.name == "ocr-rapidocr"
    assert runtime.provider_metadata("ocr", "rapidocr")["default_model"] == "PP-OCRv6-small"
    args = cli.build_cli().parser.parse_args([
        "recognize", "--provider", "rapidocr", "--input", "/tmp/source.png",
        "--languages", "zh-CN", "--languages", "en",
    ])
    assert args.model is None
    assert args.languages == ["zh-CN", "en"]
    assert args.device == "auto"
    video_args = cli.build_cli().parser.parse_args([
        "recognize-video", "--provider", "rapidocr", "--input", "/tmp/source.mp4",
        "--source-stream-index", "2",
    ])
    assert video_args.source_stream_index == 2
    detection_args = cli.build_cli().parser.parse_args([
        "detect-video-text", "--provider", "rapidocr", "--input", "/tmp/source.mp4",
        "--source-stream-index", "2", "--model", "PP-OCRv6-tiny",
    ])
    assert detection_args.model == "PP-OCRv6-tiny"
    assert "video" in runtime.provider_metadata("ocr", "rapidocr")["features"]["capabilities"]
    assert "video_detection" in runtime.provider_metadata("ocr", "rapidocr")["features"]["capabilities"]
    assert runtime.provider_metadata("ocr", "rapidocr")["features"]["language_hints"] == "multiple"


@pytest.mark.parametrize("available", [True, False])
def test_doctor_checks_pyav_without_external_tools(monkeypatch, capsys, available) -> None:
    cli = importlib.import_module("modoforge_ocr_rapidocr_runtime.cli")
    monkeypatch.setattr(cli.doctor, "OCR_PROVIDER", SimpleNamespace(health_check=lambda: (True, "ready")))
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(__version__="16.1.0") if available else None)

    assert cli.main(["doctor", "--environment-only"]) == (0 if available else 1)
    output = capsys.readouterr().out
    assert ("PyAV: OK (av=16.1.0)" if available else "PyAV: MISSING") in output
    assert "provider rapidocr: OK" in output
    assert "ffmpeg" not in output and "ffprobe" not in output


def test_install_script_exposes_video_command_launchers() -> None:
    install_script = (Path(__file__).resolve().parents[1] / "scripts" / "install" / "install.sh").read_text(encoding="utf-8")
    assert "scripts/install/local/engine.sh" in install_script
    cli_mod = importlib.import_module("modoforge_ocr_rapidocr_runtime.cli")
    parser = cli_mod.build_cli().parser if hasattr(cli_mod, "build_cli") else cli_mod.build_parser()
    subcommands = {
        name
        for action in parser._actions
        if hasattr(action, "choices") and isinstance(action.choices, dict)
        for name in action.choices
    }
    assert "detect-video-text" in subcommands
    assert "recognize-video" in subcommands


def test_rapidocr_runtime_selects_model_from_languages() -> None:
    selection = importlib.import_module("modoforge_ocr_rapidocr_runtime.model_selection")
    errors = importlib.import_module("modoforge_runtime_common.errors")

    assert selection.resolve_model(None, ["zh-CN", "en"]) == "PP-OCRv6-small"
    assert selection.resolve_model(None, ["fil", "sr-Latn"]) == "PP-OCRv6-small"
    assert selection.resolve_model(None, ["tl"]) == "PP-OCRv6-small"
    assert selection.resolve_model(None, ["ko"]) == "korean_PP-OCRv5_mobile_rec"
    assert selection.resolve_model(None, ["ru"]) == "eslav_PP-OCRv5_mobile_rec"
    assert selection.resolve_model("PP-OCRv6-tiny", ["zh-CN", "en"]) == "PP-OCRv6-tiny"
    assert selection.resolve_model("PP-OCRv6-medium", ["ja"]) == "PP-OCRv6-medium"
    for model, languages in (("PP-OCRv6-tiny", ["ja"]), ("PP-OCRv6-small", ["ko"])):
        with pytest.raises(errors.InvalidArgumentError) as failure:
            selection.resolve_model(model, languages)
        assert failure.value.reason == "languages_unsupported"
    with pytest.raises(errors.InvalidArgumentError, match="no RapidOCR model"):
        selection.resolve_model(None, ["ar"])


def test_rapidocr_manifest_uses_complete_canonical_bcp47_languages() -> None:
    manifest = importlib.import_module("modoforge_ocr_rapidocr_runtime.manifest")
    by_id = {model["id"]: model for model in manifest.SUPPORTED_MODELS}
    small = tuple(by_id["PP-OCRv6-small"]["supported_languages"])
    tiny = tuple(by_id["PP-OCRv6-tiny"]["supported_languages"])

    assert len(small) == len(set(small)) == 50
    assert len(tiny) == len(set(tiny)) == 49
    assert set(small) - set(tiny) == {"ja"}
    assert {"zh-Hans", "zh-Hant", "az-Latn", "ku-Latn", "sr-Latn", "uz-Latn"} <= set(small)
    assert all(Language.get(language).to_tag() == language for language in small)


def test_rapidocr_result_is_normalized_to_contract() -> None:
    module = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers.rapidocr")
    result = SimpleNamespace(
        boxes=[[[1, 2], [101, 2], [101, 22], [1, 22]]],
        txts=["测试 OCR"],
        scores=[0.97],
        word_results=(None,),
    )

    payload = module._normalize_result(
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


def test_rapidocr_advanced_options_map_to_upstream_contract(tmp_path: Path) -> None:
    module = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers.rapidocr")

    assert module._engine_params(
        model_paths={"det": tmp_path / "det.onnx", "rec": tmp_path / "rec.onnx"},
        use_textline_orientation=False,
        text_det_limit_side_len=960,
        text_det_thresh=0.2,
    ) == {
        "Global.model_root_dir": str(module.models_directory(module.RUNTIME.models_root)),
        "Global.use_cls": False,
        "Det.model_path": str(tmp_path / "det.onnx"),
        "Rec.model_path": str(tmp_path / "rec.onnx"),
        "Det.limit_side_len": 960,
        "Det.thresh": 0.2,
    }
    assert module._call_options(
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
    param = importlib.import_module("modoforge_ocr_rapidocr_runtime.param")

    assert set(param.ADVANCED_PARAMETERS) == {
        "use-textline-orientation", "text-det-limit-side-len", "text-det-thresh",
        "text-det-box-thresh", "text-det-unclip-ratio", "text-rec-score-thresh",
        "return-word-box",
    }


def test_rapidocr_word_results_are_normalized_to_word_geometry() -> None:
    module = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers.rapidocr")
    result = SimpleNamespace(
        boxes=[[[1, 2], [101, 2], [101, 22], [1, 22]]],
        txts=["hello world"],
        scores=[0.97],
        word_results=[(
            ("hello", 0.96, [[1, 2], [45, 2], [45, 22], [1, 22]]),
            ("world", 0.94, [[48, 2], [101, 2], [101, 22], [48, 22]]),
        )],
    )

    payload = module._normalize_result(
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


def test_video_request_rejects_non_boolean_force_detection(monkeypatch) -> None:
    command = importlib.import_module("modoforge_ocr_rapidocr_runtime.commands.recognize_video")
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


def test_video_frame_selection_uses_nearest_decoded_frame() -> None:
    module = importlib.import_module("modoforge_runtime_common.video")
    frames = [
        SimpleNamespace(pts=0, time_base=Fraction(1, 10)),
        SimpleNamespace(pts=10, time_base=Fraction(1, 10)),
        SimpleNamespace(pts=20, time_base=Fraction(1, 10)),
    ]

    selected = list(module.select_target_frames(
        frames,
        targets=[{"id": "early", "pts": 6}, {"id": "late", "pts": 17}],
        request_time_base=Fraction(1, 10),
    ))

    assert [(target["id"], frame.pts, actual_pts) for target, frame, actual_pts, _ in selected] == [
        ("early", 10, 10),
        ("late", 20, 20),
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


def test_video_frame_regions_shift_geometry_to_full_frame() -> None:
    module = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers.rapidocr")

    class Image:
        shape = (100, 200, 3)

        def __getitem__(self, key):
            return self

    result = SimpleNamespace(
        boxes=[[[1, 2], [21, 2], [21, 12], [1, 12]]],
        txts=["logo"],
        scores=[0.9],
    )

    payload = module._recognize_video_frame(
        lambda image: result,
        image=Image(),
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
    module = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers.rapidocr")
    common = importlib.import_module("modoforge_runtime_common.video_text")
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    calls = []

    def engine(image, **options):
        calls.append(options)
        return SimpleNamespace(
            boxes=[[[1, 2], [21, 2], [21, 12], [1, 12]]],
            scores=[0.91],
        )

    gate = common.VideoTextAppearanceGate()
    payload = gate.analyze(
        image,
        regions=[{"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.4}],
        actual_pts=0,
        time_base="1/1000",
        detect_region=lambda crop: module._detect_region(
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
def test_model_commands_download_selected_model(arguments, expected, monkeypatch) -> None:
    cli = importlib.import_module("modoforge_ocr_rapidocr_runtime.cli")
    providers = importlib.import_module("modoforge_ocr_rapidocr_runtime.providers")
    calls = []
    monkeypatch.setattr(cli, "configure_runtime_environment", lambda: None)
    monkeypatch.setattr(providers.OCR_PROVIDER, "download_model", lambda *, model: calls.append(model))

    assert cli.main(["models", *arguments]) == 0
    assert calls == [expected]


@pytest.mark.parametrize("command", ["recognize", "recognize-video", "detect-video-text"])
def test_unknown_provider_is_an_argument_error(command, tmp_path: Path, capsys, monkeypatch) -> None:
    cli = importlib.import_module("modoforge_ocr_rapidocr_runtime.cli")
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
        [sys.executable, "-m", "modoforge_ocr_rapidocr_runtime", command, "--envelope-error",
         "--provider", "rapidocr", "--device", "cpu", "--input", str(video)],
        input=stdin, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 20, result.stderr
    error = json.loads(result.stderr)["error"]
    assert (error["type"], error["reason"]) == ("invalid_argument", reason)
