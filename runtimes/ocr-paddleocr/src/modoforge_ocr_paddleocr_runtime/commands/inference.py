"""Bind declared CLI options and resolved inputs to an OCR provider call."""

import argparse
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modoforge_ocr_paddleocr_runtime.model_selection import resolve_model
from modoforge_ocr_paddleocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.request import assemble_provider_kwargs


def run_inference(
    args: argparse.Namespace,
    method: Callable[..., dict[str, Any]],
    input_path: Path,
    **inputs: Any,
) -> dict[str, Any]:
    options = assemble_provider_kwargs(
        RUNTIME.parameters.provider_param_specs(args.command),
        {"top": vars(args)},
        fixed={
            "input_path": input_path,
            "model": resolve_model(args.model, getattr(args, "languages", ())),
            **inputs,
        },
        provider_signature=inspect.signature(method).parameters,
    )
    return method(**options)
