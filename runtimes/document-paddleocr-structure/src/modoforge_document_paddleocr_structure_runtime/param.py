"""CLI parameter declarations for the PP-StructureV3 runtime."""

import argparse

from modoforge_document_paddleocr_structure_runtime.manifest import PROVIDER, SUPPORTED_MODELS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec


MODEL_IDS = tuple(str(model["id"]) for model in SUPPORTED_MODELS)


def parse_caps(value: str) -> dict[str, bool]:
    caps: dict[str, bool] = {}
    for assignment in value.split(","):
        capability, separator, enabled = assignment.partition("=")
        capability = capability.strip()
        enabled = enabled.strip()
        if not separator or not capability or enabled not in {"true", "false"}:
            raise argparse.ArgumentTypeError(
                "caps must be comma-separated capability=true|false values"
            )
        if capability in caps:
            raise argparse.ArgumentTypeError(f"duplicate capability: {capability}")
        caps[capability] = enabled == "true"
    return caps

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example=PROVIDER,
        request_sources=("top.provider",),
    ),
    "input": ParamSpec(
        key="input",
        description="absolute path to the source document or image",
        example="/abs/document.pdf",
        path_like_file=True,
        request_sources=("top.input",),
        provider_arg="input_path",
    ),
    "output-dir": ParamSpec(
        key="output-dir",
        description="directory for official pipeline artifacts",
        example="/abs/output",
        path_like_dir=True,
        request_sources=("top.output_dir",),
        provider_arg="output_dir",
    ),
    "model": ParamSpec(
        key="model",
        description="PP-Structure pipeline version",
        choices=MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "device": ParamSpec(
        key="device",
        description="execution device: auto, cpu, gpu, gpu:N, or xpu:N",
        default="auto",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "languages": ParamSpec(
        key="languages",
        description="BCP-47 language hint; repeat the option for multiple languages",
        action="append",
        request_sources=("top.languages",),
    ),
    "caps": ParamSpec(
        key="caps",
        description="comma-separated document capability=true|false overrides",
        type=parse_caps,
        request_sources=("top.caps",),
        provider_arg="caps",
    ),
}

COMMANDS = {
    "analyze": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("output-dir", True),
            CommandParameter("model"),
            CommandParameter("device"),
            CommandParameter("languages"),
            CommandParameter("caps"),
        ),
        providers=(("document-analysis", PROVIDER),),
    ),
}

__all__ = ["COMMANDS", "MODEL_IDS", "PARAMS"]
