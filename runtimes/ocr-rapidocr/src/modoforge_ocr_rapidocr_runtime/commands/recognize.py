"""Recognize text in one image."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from modoforge_ocr_rapidocr_runtime.errors import InvalidArgumentError
from modoforge_ocr_rapidocr_runtime.model_selection import resolve_model
from modoforge_ocr_rapidocr_runtime.providers import get_ocr_provider
from modoforge_ocr_rapidocr_runtime.runtime import RUNTIME
from modoforge_runtime_common.request import assemble_provider_kwargs, build_request_bags


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "recognize")


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise InvalidArgumentError(
            f"input image does not exist: {input_path}", reason="input_missing"
        )
    provider = get_ocr_provider(args.provider)
    provider_kwargs = assemble_provider_kwargs(
        RUNTIME.parameters.provider_param_specs("recognize"),
        build_request_bags(
            top=vars(args), modoforge={}, extra_inference_args={}, load_options=None,
        ),
        fixed={
            "input_path": input_path,
            "model": resolve_model(args.model, args.languages),
            "device": args.device,
        },
        provider_signature=inspect.signature(provider.recognize).parameters,
    )
    payload = provider.recognize(**provider_kwargs)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.result_json:
        output = Path(args.result_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


__all__ = ["add_arguments", "run"]