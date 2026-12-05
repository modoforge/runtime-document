import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

from modoforge_ocr_rapidocr_runtime import model_assets
from modoforge_ocr_rapidocr_runtime.cli import build_cli
from modoforge_ocr_rapidocr_runtime.manifest import SUPPORTED_MODELS, model_scan_rules
from modoforge_ocr_rapidocr_runtime.providers import RapidOCRRuntimeProvider
from modoforge_ocr_rapidocr_runtime.providers import rapidocr as provider_module
from modoforge_runtime_common.errors import ProviderExecutionError


class InferenceCommandsTest(unittest.TestCase):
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
                        command, "--provider", "rapidocr", "--input", str(path),
                        "--device", "cpu", "--text-det-box-thresh", "0",
                    ]
                    expected = {"input_path": path, "device": "cpu", "text_det_box_thresh": 0.0}
                    if command == "detect-video-text":
                        expected.update(model="PP-OCRv6-small", force_detection=True)
                    else:
                        argv += [
                            "--languages", "ko", "--no-use-textline-orientation",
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
                            RapidOCRRuntimeProvider, method, autospec=True, return_value={}
                        ) as provider,
                        patch("sys.stdin", io.StringIO(json.dumps(request))),
                        redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(args.func(args), 0)
                    self.assertEqual(provider.call_args.kwargs, expected)

    def test_engine_prepares_only_components_for_the_requested_roles(self):
        engines = []
        rapidocr = ModuleType("rapidocr")
        rapidocr.RapidOCR = lambda params: engines.append(params)
        prepared = []

        def ensure(root, names):
            names = list(names)
            prepared.append(names)
            return {name: Path("/models", f"{name}.onnx") for name in names}

        cases = (
            ({"roles": ("det",)}, ["PP-OCRv6_det_tiny"], {"Det"}, "PP-OCRv6-tiny"),
            (
                {"roles": ("det",)}, ["PP-OCRv6_det_small"], {"Det"}, "korean_PP-OCRv5_mobile_rec",
            ),
            (
                {},
                ["PP-OCRv6_det_small", "korean_PP-OCRv5_rec_mobile"],
                {"Det", "Rec"},
                "korean_PP-OCRv5_mobile_rec",
            ),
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
        )
        with (
            patch.dict(sys.modules, {"rapidocr": rapidocr}),
            patch.object(provider_module, "ensure_components", ensure),
        ):
            for options, names, sections, model in cases:
                warns = model == "korean_PP-OCRv5_mobile_rec" and not options
                capture = self.assertLogs if warns else self.assertNoLogs
                with capture(provider_module.log, "WARNING") as logs:
                    provider_module._engine(model, **options)
                if warns:
                    self.assertEqual(len(logs.records), 1)
                    self.assertIn("--no-use-textline-orientation", logs.output[0])
                self.assertEqual(prepared[-1], names)
                self.assertEqual(
                    {key for key in engines[-1] if key.endswith(".model_path")},
                    {f"{section}.model_path" for section in sections},
                )
                if "Rec" in sections:
                    self.assertEqual(engines[-1].get("Global.use_cls", True), "Cls" in sections)


class ModelCacheTest(unittest.TestCase):
    def _populate(self, directory: Path) -> None:
        directory.mkdir(parents=True)
        for name, (_, _, size) in model_assets.COMPONENTS.items():
            with (directory / f"{name}.onnx").open("wb") as artifact:
                artifact.truncate(size)

    def test_missing_or_truncated_component_invalidates_model(self):
        ids = [spec["id"] for spec in SUPPORTED_MODELS]
        with (
            TemporaryDirectory() as root,
            patch.object(model_assets, "bundled_models_directory", return_value=None),
        ):
            directory = model_assets.models_directory(Path(root))
            self._populate(directory)
            locate = model_scan_rules(Path(root))[("ocr", "rapidocr")].local_path_for
            for model in ids:
                with self.subTest(model=model):
                    rec = model_assets.pipeline_components(model)["rec"]
                    self.assertEqual(locate(model), directory / f"{rec}.onnx")

            (directory / "PP-OCRv6_det_tiny.onnx").unlink()
            self.assertIsNone(locate("PP-OCRv6-tiny"))
            self.assertIsNotNone(locate("PP-OCRv6-small"))
            (directory / "korean_PP-OCRv5_rec_mobile.onnx").write_bytes(b"partial")
            self.assertIsNone(locate("korean_PP-OCRv5_mobile_rec"))
            (directory / f"{model_assets.CLASSIFIER}.onnx").unlink()
            self.assertTrue(all(locate(model) is None for model in ids))

    def test_bundled_components_satisfy_default_model_without_cache(self):
        with TemporaryDirectory() as root:
            bundled = Path(root, "site-packages", "rapidocr", "models")
            self._populate(bundled)
            with patch.object(model_assets, "bundled_models_directory", return_value=bundled):
                self.assertEqual(
                    model_assets.installed_model(Path(root, "models"), "PP-OCRv6-small"),
                    bundled / "PP-OCRv6_rec_small.onnx",
                )
                self.assertEqual(
                    model_assets.ensure_components(Path(root, "models"), ["PP-OCRv6_det_small"]),
                    {"PP-OCRv6_det_small": bundled / "PP-OCRv6_det_small.onnx"},
                )
            self.assertFalse(model_assets.models_directory(Path(root, "models")).exists())


class _Response:
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def iter_content(self, chunk_size):
        yield from self.chunks


class _RequestException(Exception):
    pass


class DownloadTest(unittest.TestCase):
    payload = b"onnx-weights"

    def _download(self, response):
        component = {"fake": ("v", hashlib.sha256(self.payload).hexdigest(), len(self.payload))}
        requests = ModuleType("requests")
        requests.RequestException = _RequestException
        requests.get = get = Mock(return_value=response)
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = model_assets.models_directory(Path(root.name))
        with (
            patch.dict(model_assets.COMPONENTS, component),
            patch.object(model_assets, "bundled_models_directory", return_value=None),
            patch.dict(sys.modules, {"requests": requests}),
        ):
            try:
                return model_assets.ensure_components(Path(root.name), ["fake"])
            finally:
                self.assertTrue(get.call_args.args[0].endswith("/v/fake.onnx"))

    def test_verified_download_is_published_atomically(self):
        paths = self._download(_Response([self.payload[:4], self.payload[4:]]))
        self.assertEqual(paths, {"fake": self.directory / "fake.onnx"})
        self.assertEqual((self.directory / "fake.onnx").read_bytes(), self.payload)
        self.assertEqual(list(self.directory.glob("*.part")), [])

    def test_rejected_download_leaves_no_component(self):
        cases = (
            (_Response([self.payload[:-1] + b"X"]), "rapidocr_model_incomplete"),
            (_Response([self.payload[:5]]), "rapidocr_model_incomplete"),
            (_Response([], _RequestException("offline")), "rapidocr_model_download_failed"),
        )
        for response, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaises(ProviderExecutionError) as failure:
                    self._download(response)
                self.assertEqual(failure.exception.reason, reason)
                self.assertEqual(list(self.directory.glob("*.onnx")), [])
                self.assertEqual(list(self.directory.glob("*.part")), [])
