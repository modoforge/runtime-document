"""Inference CLI and model-cache tests for the PaddleOCR runtime."""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
from PIL import Image

from modoforge_ocr_paddleocr_runtime import cli
from modoforge_ocr_paddleocr_runtime.manifest import SUPPORTED_MODELS, model_scan_rules
from modoforge_ocr_paddleocr_runtime.model_assets import (
    FILE_SIZES,
    FILES,
    models_directory,
    pipeline_models,
)
from modoforge_ocr_paddleocr_runtime.providers import PaddleOCRRuntimeProvider
from modoforge_ocr_paddleocr_runtime.providers import paddleocr as provider_module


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
        command, "--provider", "paddleocr", "--input", str(path),
        "--device", "cpu", "--text-det-box-thresh", "0",
    ]
    expected: dict[str, object] = {"input_path": path, "device": "cpu", "text_det_box_thresh": 0.0}
    if command == "detect-video-text":
        expected.update(model="PP-OCRv6", force_detection=True)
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

    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    method = command.replace("-", "_")
    recorded = create_autospec(getattr(PaddleOCRRuntimeProvider, method), return_value={"ok": True})
    monkeypatch.setattr(PaddleOCRRuntimeProvider, method, recorded)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))

    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"ok": True}
    assert captured.err == ""
    assert recorded.call_args.kwargs == expected


@pytest.mark.parametrize("command", ["recognize", "recognize-video"])
@pytest.mark.parametrize(
    ("flags", "enabled", "warns"),
    [
        (["--languages", "ko"], False, True),
        (["--languages", "ko", "--use-textline-orientation"], True, False),
        (["--languages", "ko", "--no-use-textline-orientation"], False, False),
        ([], None, False),
    ],
)
def test_recognition_warns_only_for_implicit_script_model_orientation(
    tmp_path: Path, monkeypatch, caplog, capsys, command: str, flags: list[str], enabled: bool | None, warns: bool,
) -> None:
    request = {"time_base": "1/24", "targets": [{"id": "frame", "pts": 0}]}
    path = tmp_path / "sample.png"
    Image.new("RGB", (8, 8)).save(path)

    pipeline = Mock()
    pipeline.predict.return_value = []

    def process_targets(*, process_frame, **_kwargs):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        return [process_frame(image, 0), process_frame(image, 1)]

    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(provider_module, "_pipeline", lambda *_a, **_kw: pipeline)
    monkeypatch.setattr(provider_module, "process_video_targets", process_targets)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))

    with caplog.at_level(logging.WARNING, logger=provider_module.log.name):
        assert cli.main([
            command, "--provider", "paddleocr", "--device", "cpu", "--input", str(path), *flags,
        ]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    if command == "recognize-video":
        assert len(payload["frames"]) == 2
        assert all(item["result"]["provider"] == "paddleocr" for item in payload["frames"])
    else:
        assert payload["provider"] == "paddleocr"
    assert captured.err == ""

    if warns:
        assert len(caplog.records) == 1
        assert "--no-use-textline-orientation" in caplog.records[0].getMessage()
    else:
        assert caplog.records == []
    expected = {} if enabled is None else {"use_textline_orientation": enabled}
    assert [call.kwargs for call in pipeline.predict.call_args_list] == [expected] * (
        2 if command == "recognize-video" else 1
    )


def test_missing_shared_component_invalidates_every_pipeline(tmp_path: Path) -> None:
    ids = [spec["id"] for spec in SUPPORTED_MODELS]
    directory = models_directory(tmp_path)
    locate = model_scan_rules(tmp_path)[("ocr", "paddleocr")].local_path_for
    for name, sizes in FILE_SIZES.items():
        component = directory / name
        component.mkdir(parents=True)
        for filename, size in zip(FILES, sizes, strict=True):
            with (component / filename).open("wb") as artifact:
                artifact.truncate(size)

    tiers = {"PP-OCRv6": "medium", "PP-OCRv6_small": "small", "PP-OCRv6_tiny": "tiny"}
    for model in ids:
        tier = tiers.get(model)
        names = pipeline_models(model)
        assert names["text_detection_model_name"] == f"PP-OCRv6_{tier or 'medium'}_det"
        assert locate(model) == directory / (f"PP-OCRv6_{tier}_rec" if tier else model)

    (directory / "PP-OCRv6_tiny_det" / "inference.json").unlink()
    assert locate("PP-OCRv6_tiny") is None
    assert locate("PP-OCRv6_small") is not None
    (directory / "korean_PP-OCRv5_mobile_rec" / "inference.pdiparams").write_bytes(b"partial")
    assert locate("korean_PP-OCRv5_mobile_rec") is None
    assert locate("PP-OCRv6") is not None
    (directory / "UVDoc" / "inference.yml").unlink()
    assert all(locate(model) is None for model in ids)
