"""Contract tests for the PaddlePaddle wheel URL selector."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def wheel_url():
    return runpy.run_path(str(ROOT / "scripts/install/deps/paddle_wheel.py"))["wheel_url"]


@pytest.mark.parametrize(("tag", "version"), [("cu126", "3.3.1"), ("cu129", "3.4.0"), ("cu130", "3.4.0")])
def test_linux_cuda_builds(wheel_url, tag: str, version: str) -> None:
    url = wheel_url(tag, "linux_x86_64", "cp312")
    assert url.endswith(f"/{tag}/paddlepaddle-gpu/paddlepaddle_gpu-{version}-cp312-cp312-linux_x86_64.whl")


def test_platform_specific_wheels(wheel_url) -> None:
    assert "/cpu/paddlepaddle/paddlepaddle-3.3.1-" in wheel_url("cpu", "macosx_11_0_arm64", "cp313")
    assert "paddlepaddle_gpu-3.3.1-" in wheel_url("cu129", "linux_aarch64", "cp312")


@pytest.mark.parametrize(
    ("tag", "platform", "python"),
    [
        ("cu128", "linux_x86_64", "cp312"),
        ("cu129", "linux_aarch64", "cp311"),
        ("cu129", "macosx_11_0_arm64", "cp312"),
    ],
)
def test_unsupported_wheel_combinations_are_rejected(wheel_url, tag: str, platform: str, python: str) -> None:
    with pytest.raises(ValueError):
        wheel_url(tag, platform, python)
