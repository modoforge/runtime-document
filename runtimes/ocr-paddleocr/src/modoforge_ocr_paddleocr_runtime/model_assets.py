"""Paddle static inference assets used by the OCR pipeline."""

import shutil
import stat
from collections.abc import Iterable
from pathlib import Path

from modoforge_runtime_common.errors import ProviderExecutionError


V6_TIERS = {"PP-OCRv6": "medium", "PP-OCRv6_small": "small", "PP-OCRv6_tiny": "tiny"}

# Byte lengths for PaddleX 3.8, from huggingface.co/PaddlePaddle/<model>/tree/main.
FILES = ("inference.json", "inference.pdiparams", "inference.yml")
FILE_SIZES = {
    "PP-OCRv6_medium_det": (312_150, 61_960_476, 886),
    "PP-OCRv6_medium_rec": (221_814, 76_465_087, 150_580),
    "PP-OCRv6_small_det": (229_307, 9_817_888, 885),
    "PP-OCRv6_small_rec": (208_004, 21_074_618, 150_579),
    "PP-OCRv6_tiny_det": (229_184, 1_718_055, 883),
    "PP-OCRv6_tiny_rec": (108_959, 4_420_410, 55_571),
    "PP-LCNet_x1_0_doc_ori": (104_441, 6_754_166, 766),
    "PP-LCNet_x1_0_textline_ori": (104_399, 6_743_918, 735),
    "UVDoc": (190_986, 32_054_311, 330),
    "eslav_PP-OCRv5_mobile_rec": (217_712, 7_811_519, 4_538),
    "arabic_PP-OCRv5_mobile_rec": (217_712, 7_922_839, 6_165),
    "cyrillic_PP-OCRv5_mobile_rec": (217_712, 7_972_691, 6_991),
    "devanagari_PP-OCRv5_mobile_rec": (217_712, 7_836_203, 5_027),
    "korean_PP-OCRv5_mobile_rec": (217_724, 13_342_671, 96_039),
    "th_PP-OCRv5_mobile_rec": (217_712, 7_814_907, 4_667),
    "el_PP-OCRv5_mobile_rec": (217_712, 7_732_627, 3_317),
    "te_PP-OCRv5_mobile_rec": (217_712, 7_822_651, 4_795),
    "ta_PP-OCRv5_mobile_rec": (217_712, 7_809_583, 4_579),
}


def pipeline_models(model: str) -> dict[str, str]:
    tier = V6_TIERS.get(model)
    return {
        "text_recognition_model_name": f"PP-OCRv6_{tier}_rec" if tier else model,
        "text_detection_model_name": f"PP-OCRv6_{tier or 'medium'}_det",
        "doc_orientation_classify_model_name": "PP-LCNet_x1_0_doc_ori",
        "doc_unwarping_model_name": "UVDoc",
        "textline_orientation_model_name": "PP-LCNet_x1_0_textline_ori",
    }


def component_ready(directory: Path, name: str) -> bool:
    for filename, size in zip(FILES, FILE_SIZES[name], strict=True):
        path = directory / name / filename
        try:
            metadata = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
            return False
    return True


def models_directory(root: Path) -> Path:
    return root / "_cache" / "paddlex" / "official_models"


def installed_model(directory: Path, model: str) -> Path | None:
    models = pipeline_models(model)
    if all(component_ready(directory, name) for name in models.values()):
        return directory / models["text_recognition_model_name"]
    return None


def ensure_components(directory: Path, names: Iterable[str]) -> None:
    from filelock import FileLock
    from paddlex.inference.utils.official_models import official_models

    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        if component_ready(directory, name):
            continue
        with FileLock(directory / f".{name}.lock"):
            if component_ready(directory, name):
                continue
            # PaddleX treats any existing directory as a complete download.
            path = directory / name
            if path.is_symlink() or not path.is_dir():
                path.unlink(missing_ok=True)
            else:
                shutil.rmtree(path)
            try:
                official_models.get_model_path(name)
            except Exception as exc:
                raise ProviderExecutionError(
                    f"Could not download PaddleOCR model component {name}: {exc}",
                    reason="paddleocr_model_download_failed",
                ) from exc
            if not component_ready(directory, name):
                raise ProviderExecutionError(
                    f"Incomplete PaddleOCR model component: {name}",
                    reason="paddleocr_model_incomplete",
                )
