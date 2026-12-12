import runpy
import unittest
from pathlib import Path


wheel_url = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/install/deps/paddle_wheel.py")
)["wheel_url"]


class PaddleWheelTest(unittest.TestCase):
    def test_linux_cuda_builds(self):
        for tag, version in (("cu126", "3.3.1"), ("cu129", "3.4.0"), ("cu130", "3.4.0")):
            with self.subTest(tag=tag):
                url = wheel_url(tag, "linux_x86_64", "cp312")
                self.assertTrue(
                    url.endswith(
                        f"/{tag}/paddlepaddle-gpu/paddlepaddle_gpu-{version}-cp312-cp312-linux_x86_64.whl"
                    )
                )

    def test_platform_specific_wheels(self):
        self.assertIn(
            "/cpu/paddlepaddle/paddlepaddle-3.3.1-", wheel_url("cpu", "macosx_11_0_arm64", "cp313")
        )
        self.assertIn("paddlepaddle_gpu-3.3.1-", wheel_url("cu129", "linux_aarch64", "cp312"))
        for tag, platform, python in (
            ("cu128", "linux_x86_64", "cp312"),
            ("cu129", "linux_aarch64", "cp311"),
            ("cu129", "macosx_11_0_arm64", "cp312"),
        ):
            with (
                self.subTest(tag=tag, platform=platform, python=python),
                self.assertRaises(ValueError),
            ):
                wheel_url(tag, platform, python)
