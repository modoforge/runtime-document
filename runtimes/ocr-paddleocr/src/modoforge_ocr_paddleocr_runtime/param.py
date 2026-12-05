"""CLI parameter declarations for the PaddleOCR runtime."""

from modoforge_ocr_paddleocr_runtime.manifest import PROVIDER, SUPPORTED_MODELS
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
        description="PaddleOCR model generation",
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
        description="execution device: auto, cpu, gpu, gpu:N, or xpu:N",
        default="auto",
        request_sources=("top.device",),
        provider_arg="device",
    ),
    "use-doc-orientation-classify": ParamSpec(
        key="use-doc-orientation-classify",
        description="classify the whole document image as 0, 90, 180, or 270 degrees and rotate it upright before OCR",
        action="boolean_optional",
        request_sources=("top.use_doc_orientation_classify",),
        provider_arg="use_doc_orientation_classify",
    ),
    "use-doc-unwarping": ParamSpec(
        key="use-doc-unwarping",
        description="rectify perspective distortion, page curl, and camera deformation before text detection",
        action="boolean_optional",
        request_sources=("top.use_doc_unwarping",),
        provider_arg="use_doc_unwarping",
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
        description="resize boundary in pixels applied before text detection",
        type=int,
        request_sources=("top.text_det_limit_side_len",),
        provider_arg="text_det_limit_side_len",
    ),
    "text-det-thresh": ParamSpec(
        key="text-det-thresh",
        description="pixel probability threshold in the detector map; lower values include more candidate text pixels and may increase false positives",
        type=float,
        request_sources=("top.text_det_thresh",),
        provider_arg="text_det_thresh",
    ),
    "text-det-box-thresh": ParamSpec(
        key="text-det-box-thresh",
        description="minimum average detector score required to retain a candidate text box after pixel grouping",
        type=float,
        request_sources=("top.text_det_box_thresh",),
        provider_arg="text_det_box_thresh",
    ),
    "text-det-unclip-ratio": ParamSpec(
        key="text-det-unclip-ratio",
        description="text polygon expansion ratio; larger values add more context around detected glyphs but can merge nearby lines",
        type=float,
        request_sources=("top.text_det_unclip_ratio",),
        provider_arg="text_det_unclip_ratio",
    ),
    "text-rec-score-thresh": ParamSpec(
        key="text-rec-score-thresh",
        description="minimum recognition confidence required to retain a recognized text line in the OCR result",
        type=float,
        request_sources=("top.text_rec_score_thresh",),
        provider_arg="text_rec_score_thresh",
    ),
    "return-word-box": ParamSpec(
        key="return-word-box",
        description="request word-level text, confidence, and geometry from PaddleOCR in addition to line-level results",
        action="boolean_optional",
        request_sources=("top.return_word_box",),
        provider_arg="return_word_box",
    ),
}

COMMANDS = {
    "recognize": CommandSpec(
        parameters=(
            CommandParameter("provider", True),
            CommandParameter("input", True),
            CommandParameter("result-json"),
            CommandParameter("model"),
            CommandParameter("languages"),
            CommandParameter("device"),
            CommandParameter("use-doc-orientation-classify"),
            CommandParameter("use-doc-unwarping"),
            CommandParameter("use-textline-orientation"),
            CommandParameter("text-det-limit-side-len"),
            CommandParameter("text-det-thresh"),
            CommandParameter("text-det-box-thresh"),
            CommandParameter("text-det-unclip-ratio"),
            CommandParameter("text-rec-score-thresh"),
            CommandParameter("return-word-box"),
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
            CommandParameter("use-textline-orientation"),
            CommandParameter("text-det-limit-side-len"),
            CommandParameter("text-det-thresh"),
            CommandParameter("text-det-box-thresh"),
            CommandParameter("text-det-unclip-ratio"),
            CommandParameter("text-rec-score-thresh"),
            CommandParameter("return-word-box"),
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