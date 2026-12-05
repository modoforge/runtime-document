"""CLI parameter declarations for the MinerU runtime."""

import argparse

from modoforge_document_mineru_runtime.manifest import PROVIDER, SUPPORTED_MODELS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec


MODES = ("auto", "txt", "ocr")
ENGINES = ("pipeline", "vlm-engine", "hybrid-engine")
EFFORTS = ("medium", "high")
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
        description="absolute path to the source document",
        example="/abs/input.pdf",
        path_like_file=True,
        request_sources=("top.input",),
        provider_arg="input_path",
    ),
    "output-dir": ParamSpec(
        key="output-dir",
        description="directory for MinerU output artifacts",
        example="/abs/output",
        path_like_dir=True,
        request_sources=("top.output_dir",),
        provider_arg="output_dir",
    ),
    "model": ParamSpec(
        key="model",
        description="MinerU model resource bundle",
        choices=MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "engine": ParamSpec(
        key="engine",
        description="MinerU parsing engine",
        default="pipeline",
        choices=ENGINES,
        request_sources=("modoforge.engine",),
        provider_arg="engine",
    ),
    "device": ParamSpec(
        key="device",
        description="execution device: auto, cpu, apple-silicon, cuda, or cuda:N",
        default="auto",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "languages": ParamSpec(
        key="languages",
        description="BCP-47 language hint; repeatable for the shared runtime protocol",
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
    "mode": ParamSpec(
        key="mode",
        description="MinerU pipeline parsing method",
        default="auto",
        choices=MODES,
        request_sources=("modoforge.mode",),
        provider_arg="mode",
    ),
    "effort": ParamSpec(
        key="effort",
        description="MinerU hybrid parsing effort",
        default="medium",
        choices=EFFORTS,
        request_sources=("modoforge.effort",),
        provider_arg="effort",
    ),
}

COMMANDS = {
    "analyze": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("output-dir", True),
            CommandParameter("model"),
            CommandParameter("engine"),
            CommandParameter("device"),
            CommandParameter("languages"),
            CommandParameter("caps"),
            CommandParameter("mode"),
            CommandParameter("effort"),
        ),
        providers=(("document-analysis", PROVIDER),),
    ),
}

__all__ = ["COMMANDS", "EFFORTS", "ENGINES", "MODEL_IDS", "MODES", "PARAMS"]