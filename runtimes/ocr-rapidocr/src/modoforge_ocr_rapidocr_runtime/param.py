"""CLI parameter declarations for the RapidOCR runtime."""

from modoforge_ocr_rapidocr_runtime.manifest import PROVIDER, SUPPORTED_MODELS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec


MODEL_IDS = tuple(str(model["id"]) for model in SUPPORTED_MODELS)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example=PROVIDER,
        request_sources=("top.provider",),
    ),
    "input": ParamSpec(
        key="input",
        description="absolute path to the source image or video",
        example="/abs/input.mp4",
        path_like_file=True,
        request_sources=("top.input",),
        provider_arg="input_path",
    ),
    "source-stream-index": ParamSpec(
        key="source-stream-index",
        description="absolute zero-based source video stream index",
        default=0,
        type=int,
        request_sources=("top.source_stream_index",),
        provider_arg="source_stream_index",
    ),
    "result-json": ParamSpec(
        key="result-json",
        description="optional path for the OCR JSON result; stdout is used when omitted",
        example="/abs/result.json",
        request_sources=("top.result_json",),
    ),
    "model": ParamSpec(
        key="model",
        description="RapidOCR model; omit to choose from language hints",
        choices=MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    "languages": ParamSpec(
        key="languages",
        description="BCP-47 language hint; repeat the option for multiple languages",
        action="append",
        request_sources=("top.languages",),
    ),
    "device": ParamSpec(
        key="device",
        description="execution device: auto or cpu",
        default="auto",
        choices=("auto", "cpu"),
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "use-textline-orientation": ParamSpec(
        key="use-textline-orientation",
        description=(
            "correct upside-down text lines before recognition (0/180 degrees); "
            "on by default for PP-OCRv6, off with a warning for PP-OCRv5 script recognizers "
            "because the classifier can misclassify upright lines. Set either switch to avoid the warning"
        ),
        action="boolean_optional",
        request_sources=("top.use_textline_orientation",),
        provider_arg="use_textline_orientation",
    ),
    "text-det-limit-side-len": ParamSpec(
        key="text-det-limit-side-len",
        description="detector resize boundary in pixels; limit-type controls whether it targets the shorter or longer side",
        type=int,
        request_sources=("top.text_det_limit_side_len",),
        provider_arg="text_det_limit_side_len",
    ),
    "text-det-thresh": ParamSpec(
        key="text-det-thresh",
        description="pixel probability threshold used to form candidate text regions in the detector map",
        type=float,
        request_sources=("top.text_det_thresh",),
        provider_arg="text_det_thresh",
    ),
    "text-det-box-thresh": ParamSpec(
        key="text-det-box-thresh",
        description="minimum average detector score required to retain a candidate text box",
        type=float,
        request_sources=("top.text_det_box_thresh",),
        provider_arg="text_det_box_thresh",
    ),
    "text-det-unclip-ratio": ParamSpec(
        key="text-det-unclip-ratio",
        description="text polygon expansion ratio; larger values include more surrounding context",
        type=float,
        request_sources=("top.text_det_unclip_ratio",),
        provider_arg="text_det_unclip_ratio",
    ),
    "text-rec-score-thresh": ParamSpec(
        key="text-rec-score-thresh",
        description="minimum recognition confidence required to retain a recognized text line",
        type=float,
        request_sources=("top.text_rec_score_thresh",),
        provider_arg="text_rec_score_thresh",
    ),
    "return-word-box": ParamSpec(
        key="return-word-box",
        description="return word-level text, confidence, and geometry in addition to line-level OCR results",
        action="boolean_optional",
        request_sources=("top.return_word_box",),
        provider_arg="return_word_box",
    ),
}

ADVANCED_PARAMETERS = (
    "use-textline-orientation",
    "text-det-limit-side-len",
    "text-det-thresh",
    "text-det-box-thresh",
    "text-det-unclip-ratio",
    "text-rec-score-thresh",
    "return-word-box",
)

COMMANDS = {
    "recognize": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("result-json"),
            CommandParameter("model"),
            CommandParameter("languages"),
            CommandParameter("device"),
            *(CommandParameter(key) for key in ADVANCED_PARAMETERS),
        ),
        providers=(("ocr", PROVIDER),),
    ),
    "recognize-video": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("source-stream-index"),
            CommandParameter("model"),
            CommandParameter("languages"),
            CommandParameter("device"),
            *(CommandParameter(key) for key in ADVANCED_PARAMETERS),
        ),
        providers=(("ocr", PROVIDER),),
    ),
    "detect-video-text": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("source-stream-index"),
            CommandParameter("model"),
            CommandParameter("device"),
            CommandParameter("text-det-limit-side-len"),
            CommandParameter("text-det-thresh"),
            CommandParameter("text-det-box-thresh"),
            CommandParameter("text-det-unclip-ratio"),
        ),
        providers=(("ocr", PROVIDER),),
    ),
}

__all__ = ["COMMANDS", "MODEL_IDS", "PARAMS"]