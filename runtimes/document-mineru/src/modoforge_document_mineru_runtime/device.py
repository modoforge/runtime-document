"""Backends fixed by the installed packages, and the device used for one analysis."""

from __future__ import annotations

import importlib.util
import os
import platform

from modoforge_runtime_common.errors import InvalidArgumentError


# MinerU runs its small models on Torch only when all of these are importable.
TORCH_MODULES = ("torch", "torchvision", "transformers", "accelerate", "safetensors")


def small_backend() -> str:
    return "torch" if all(_installed(name) for name in TORCH_MODULES) else "onnx"


def vlm_engine() -> str:
    return "vllm" if _installed("vllm") else "llama-cpp"


def resolve_device(requested: str) -> str:
    """Return cpu, mps, cuda or cuda:N, or raise when this installation cannot use it."""
    device = requested.strip().lower()
    if device == "auto":
        device = "cuda" if _cuda_devices() else "mps" if _apple_silicon() else "cpu"
    kind, separator, index = device.partition(":")
    if kind not in {"cpu", "mps", "cuda"} or (
        separator and (kind != "cuda" or not index.isdigit())
    ):
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; expected auto, cpu, mps, cuda, or cuda:N",
            reason="unsupported_device",
        )
    if index and vlm_engine() != "vllm":
        # llama.cpp computes through Vulkan and picks its own GPU.
        raise InvalidArgumentError(
            f"unsupported device {requested!r}; this installation cannot pin a GPU, use cuda",
            reason="unsupported_device",
        )
    problem = _unavailable(kind, int(index or 0))
    if problem:
        raise InvalidArgumentError(
            f"requested device {device!r} is not available: {problem}",
            reason="device_unavailable",
        )
    return device


def subprocess_environment(device: str) -> dict[str, str]:
    """Environment that makes a MinerU subprocess compute on a resolved device."""
    environment = os.environ.copy()
    kind, _, index = device.partition(":")
    environment["MINERU_DEVICE_MODE"] = kind
    if kind == "cpu":
        environment["MINERU_MODEL_ONNX_DEVICE"] = "cpu"
        environment["MINERU_LLAMA_CPP_BACKEND"] = "cpu"
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif index:
        # The index counts the devices this process may use, which the caller can restrict.
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        environment["CUDA_VISIBLE_DEVICES"] = visible.split(",")[int(index)] if visible else index
    return environment


def _unavailable(kind: str, index: int) -> str | None:
    if kind == "cuda":
        devices = _cuda_devices()
        return None if index < devices else f"found {devices} CUDA devices"
    if kind == "mps":
        return None if _apple_silicon() else "MPS needs macOS on Apple Silicon"
    if platform.system() == "Darwin":
        return "MinerU cannot keep its language model off the GPU on macOS"
    if vlm_engine() == "vllm":
        return "this installation runs the language model with vLLM, which needs CUDA"
    return None


def _cuda_devices() -> int:
    # The ONNX small models and llama.cpp never use CUDA, so only Torch installations count.
    if small_backend() != "torch":
        return 0
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


__all__ = ["resolve_device", "small_backend", "subprocess_environment", "vlm_engine"]
