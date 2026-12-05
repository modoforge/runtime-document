import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from modoforge_ocr_paddleocr_runtime.cli import build_cli
from modoforge_ocr_paddleocr_runtime.manifest import SUPPORTED_MODELS, model_scan_rules
from modoforge_ocr_paddleocr_runtime.model_assets import (
    FILE_SIZES,
    FILES,
    models_directory,
    pipeline_models,
)
from modoforge_ocr_paddleocr_runtime.model_selection import resolve_model
from modoforge_ocr_paddleocr_runtime.providers import PaddleOCRRuntimeProvider
from modoforge_ocr_paddleocr_runtime.providers import paddleocr as provider_module
from modoforge_runtime_common.errors import InvalidArgumentError


class InferenceCommandsTest(unittest.TestCase):
    def test_language_selection_across_tiers(self):
        self.assertEqual(resolve_model(None, ["ja"]), "PP-OCRv6")
        self.assertEqual(resolve_model(None, ["ko"]), "korean_PP-OCRv5_mobile_rec")
        self.assertEqual(resolve_model("PP-OCRv6_small", ["ja"]), "PP-OCRv6_small")
        self.assertEqual(resolve_model("PP-OCRv6_tiny", ["en"]), "PP-OCRv6_tiny")
        with self.assertRaises(InvalidArgumentError) as failure:
            resolve_model("PP-OCRv6_tiny", ["ja"])
        self.assertEqual(failure.exception.reason, "languages_unsupported")

    def test_cli_forwards_only_requested_options(self):
        request = {
            "time_base": "1/24",
            "targets": [{"id": "frame", "pts": 0}],
            "force_detection": True,
        }
        parser = build_cli().parser
        with TemporaryDirectory() as root:
            path = Path(root, "input").resolve()
            path.touch()
            for command in ("recognize", "recognize-video", "detect-video-text"):
                with self.subTest(command=command):
                    argv = [
                        command,
                        "--provider",
                        "paddleocr",
                        "--input",
                        str(path),
                        "--device",
                        "cpu",
                        "--text-det-box-thresh",
                        "0",
                    ]
                    expected = {"input_path": path, "device": "cpu", "text_det_box_thresh": 0.0}
                    if command == "detect-video-text":
                        expected.update(model="PP-OCRv6", force_detection=True)
                    else:
                        argv += [
                            "--languages",
                            "ko",
                            "--no-use-textline-orientation",
                            "--return-word-box",
                        ]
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

                    args = parser.parse_args(argv)
                    method = command.replace("-", "_")
                    with (
                        patch.object(
                            PaddleOCRRuntimeProvider, method, autospec=True, return_value={}
                        ) as provider,
                        patch("sys.stdin", io.StringIO(json.dumps(request))),
                        redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(args.func(args), 0)
                    self.assertEqual(provider.call_args.kwargs, expected)

    def test_recognition_warns_only_for_implicit_script_model_orientation(self):
        request = {"time_base": "1/24", "targets": [{"id": "frame", "pts": 0}]}
        cases = (
            (["--languages", "ko"], False, True),
            (["--languages", "ko", "--use-textline-orientation"], True, False),
            (["--languages", "ko", "--no-use-textline-orientation"], False, False),
            ([], None, False),
        )
        parser = build_cli().parser
        pipeline = Mock()
        pipeline.predict.return_value = []

        def process_targets(*, process_frame, **_):
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            return [process_frame(image, 0), process_frame(image, 1)]

        with (
            TemporaryDirectory() as root,
            patch.object(provider_module, "_pipeline", return_value=pipeline),
            patch.object(provider_module, "process_video_targets", process_targets),
            redirect_stdout(io.StringIO()),
        ):
            path = Path(root, "sample.png")
            Image.new("RGB", (8, 8)).save(path)
            for command in ("recognize", "recognize-video"):
                for flags, enabled, warns in cases:
                    with self.subTest(command=command, flags=flags):
                        args = parser.parse_args([
                            command, "--provider", "paddleocr", "--device", "cpu",
                            "--input", str(path), *flags,
                        ])
                        capture = self.assertLogs if warns else self.assertNoLogs
                        pipeline.predict.reset_mock()
                        with (
                            capture(provider_module.log, "WARNING") as logs,
                            patch("sys.stdin", io.StringIO(json.dumps(request))),
                        ):
                            self.assertEqual(args.func(args), 0)
                        if warns:
                            self.assertEqual(len(logs.records), 1)
                            self.assertIn("--no-use-textline-orientation", logs.output[0])
                        expected = {} if enabled is None else {"use_textline_orientation": enabled}
                        self.assertEqual(
                            [call.kwargs for call in pipeline.predict.call_args_list],
                            [expected] * (2 if command == "recognize-video" else 1),
                        )


class ModelCacheTest(unittest.TestCase):
    def test_missing_shared_component_invalidates_every_pipeline(self):
        ids = [spec["id"] for spec in SUPPORTED_MODELS]
        with TemporaryDirectory() as root:
            directory = models_directory(Path(root))
            locate = model_scan_rules(Path(root))[("ocr", "paddleocr")].local_path_for
            for name, sizes in FILE_SIZES.items():
                component = directory / name
                component.mkdir(parents=True)
                for filename, size in zip(FILES, sizes, strict=True):
                    with (component / filename).open("wb") as artifact:
                        artifact.truncate(size)
            tiers = {"PP-OCRv6": "medium", "PP-OCRv6_small": "small", "PP-OCRv6_tiny": "tiny"}
            for model in ids:
                with self.subTest(model=model):
                    tier = tiers.get(model)
                    names = pipeline_models(model)
                    self.assertEqual(
                        names["text_detection_model_name"], f"PP-OCRv6_{tier or 'medium'}_det"
                    )
                    self.assertEqual(
                        locate(model), directory / (f"PP-OCRv6_{tier}_rec" if tier else model)
                    )

            (directory / "PP-OCRv6_tiny_det" / "inference.json").unlink()
            self.assertIsNone(locate("PP-OCRv6_tiny"))
            self.assertIsNotNone(locate("PP-OCRv6_small"))
            (directory / "korean_PP-OCRv5_mobile_rec" / "inference.pdiparams").write_bytes(
                b"partial"
            )
            self.assertIsNone(locate("korean_PP-OCRv5_mobile_rec"))
            self.assertIsNotNone(locate("PP-OCRv6"))
            (directory / "UVDoc" / "inference.yml").unlink()
            self.assertTrue(all(locate(model) is None for model in ids))
