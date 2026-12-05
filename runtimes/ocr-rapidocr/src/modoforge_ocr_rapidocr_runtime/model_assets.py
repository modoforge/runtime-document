"""RapidOCR ONNX components shared by model pulls, model scans and inference."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from collections.abc import Iterable
from importlib.util import find_spec
from pathlib import Path

from modoforge_runtime_common.errors import ProviderExecutionError


RELEASE_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
V6_TIERS = {"PP-OCRv6-small": "small", "PP-OCRv6-tiny": "tiny", "PP-OCRv6-medium": "medium"}
# Model id -> RapidOCR Rec.lang_type for script-specific PP-OCRv5 recognizers.
V5_RECOGNIZERS = {
    "eslav_PP-OCRv5_mobile_rec": "eslav",
    "cyrillic_PP-OCRv5_mobile_rec": "cyrillic",
    "devanagari_PP-OCRv5_mobile_rec": "devanagari",
    "korean_PP-OCRv5_mobile_rec": "korean",
    "th_PP-OCRv5_mobile_rec": "th",
    "el_PP-OCRv5_mobile_rec": "el",
    "te_PP-OCRv5_mobile_rec": "te",
    "ta_PP-OCRv5_mobile_rec": "ta",
}
V5_DETECTOR_TIER = "small"
CLASSIFIER = "ch_ppocr_mobile_v2.0_cls_mobile"

# Release path, SHA-256 and byte length from RapidOCR 3.10.0 default_models.yaml.
COMPONENTS = {
    "PP-OCRv6_det_tiny": (
        "PP-OCRv6/det",
        "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
        1_829_618,
    ),
    "PP-OCRv6_det_small": (
        "PP-OCRv6/det",
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
        9_929_594,
    ),
    "PP-OCRv6_det_medium": (
        "PP-OCRv6/det",
        "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
        62_119_454,
    ),
    "PP-OCRv6_rec_tiny": (
        "PP-OCRv6/rec",
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b",
        4_489_813,
    ),
    "PP-OCRv6_rec_small": (
        "PP-OCRv6/rec",
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
        21_234_383,
    ),
    "PP-OCRv6_rec_medium": (
        "PP-OCRv6/rec",
        "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
        76_629_984,
    ),
    CLASSIFIER: (
        "PP-OCRv4/cls",
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
        585_532,
    ),
    "eslav_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab",
        7_911_802,
    ),
    "cyrillic_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711",
        8_074_092,
    ),
    "devanagari_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e",
        7_940_361,
    ),
    "korean_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b",
        13_488_748,
    ),
    "th_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e",
        7_915_294,
    ),
    "el_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "b4368bccd557123c702b7549fee6cd1e94b581337d1c9b65310f109131542b7f",
        7_832_350,
    ),
    "te_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "a3690451b50028a09a3316a1274f7c05728151ea3f8fd392696397a7fefcbd92",
        7_923_102,
    ),
    "ta_PP-OCRv5_rec_mobile": (
        "PP-OCRv5/rec",
        "a42448808b7dea87597336f12438935f40353f1949e8360acd9e06b4da21bfe1",
        7_909_926,
    ),
}
DOWNLOAD_TIMEOUT_SECONDS = 60
CHUNK_SIZE = 1 << 20


def pipeline_components(model: str) -> dict[str, str]:
    """Return the detector, orientation classifier and recognizer names for a model."""
    tier = V6_TIERS.get(model)
    if tier is not None:
        return {
            "det": f"PP-OCRv6_det_{tier}",
            "cls": CLASSIFIER,
            "rec": f"PP-OCRv6_rec_{tier}",
        }
    if model in V5_RECOGNIZERS:
        return {
            "det": f"PP-OCRv6_det_{V5_DETECTOR_TIER}",
            "cls": CLASSIFIER,
            "rec": f"{V5_RECOGNIZERS[model]}_PP-OCRv5_rec_mobile",
        }
    raise ProviderExecutionError(
        f"RapidOCR model has no configured components: {model}",
        reason="rapidocr_model_unsupported",
    )


def models_directory(root: Path) -> Path:
    return root / "_cache" / "rapidocr" / "models"


def bundled_models_directory() -> Path | None:
    spec = find_spec("rapidocr")
    if spec is None or spec.origin is None:
        return None
    directory = Path(spec.origin).parent / "models"
    return directory if directory.is_dir() else None


def component_path(root: Path, name: str) -> Path | None:
    """Return a complete local copy of a component, preferring wheel-bundled files."""
    filename = f"{name}.onnx"
    candidates = [models_directory(root) / filename]
    bundled = bundled_models_directory()
    if bundled is not None:
        candidates.insert(0, bundled / filename)
    for path in candidates:
        if _has_expected_size(path, COMPONENTS[name][2]):
            return path
    return None


def installed_model(root: Path, model: str) -> Path | None:
    paths = {role: component_path(root, name) for role, name in pipeline_components(model).items()}
    if any(path is None for path in paths.values()):
        return None
    return paths["rec"]


def ensure_components(root: Path, names: Iterable[str]) -> dict[str, Path]:
    """Download missing components into the ModoForge cache and return their paths."""
    directory = models_directory(root)
    paths: dict[str, Path] = {}
    for name in dict.fromkeys(names):
        path = component_path(root, name)
        if path is None:
            from filelock import FileLock

            directory.mkdir(parents=True, exist_ok=True)
            with FileLock(directory / f".{name}.lock"):
                path = component_path(root, name) or _download(directory, name)
        paths[name] = path
    return paths


def _download(directory: Path, name: str) -> Path:
    import requests

    release_path, sha256, size = COMPONENTS[name]
    target = directory / f"{name}.onnx"
    url = f"{RELEASE_URL}/{release_path}/{name}.onnx"
    digest = hashlib.sha256()
    written = 0
    descriptor, partial = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as output:
            try:
                with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        output.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
            except requests.RequestException as exc:
                raise ProviderExecutionError(
                    f"Could not download RapidOCR model component {name}: {exc}",
                    reason="rapidocr_model_download_failed",
                ) from exc
            output.flush()
            os.fsync(output.fileno())
        if written != size or digest.hexdigest() != sha256:
            raise ProviderExecutionError(
                f"Incomplete RapidOCR model component {name}: expected {size} bytes "
                f"with SHA-256 {sha256}, received {written} bytes "
                f"with SHA-256 {digest.hexdigest()}",
                reason="rapidocr_model_incomplete",
            )
        # mkstemp creates owner-only files; publish with the normal umask permissions.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(partial, 0o666 & ~umask)
        os.replace(partial, target)
    finally:
        Path(partial).unlink(missing_ok=True)
    return target


def _has_expected_size(path: Path, size: int) -> bool:
    try:
        metadata = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISREG(metadata.st_mode) and metadata.st_size == size


__all__ = [
    "CLASSIFIER",
    "COMPONENTS",
    "V5_RECOGNIZERS",
    "V6_TIERS",
    "component_path",
    "ensure_components",
    "installed_model",
    "models_directory",
    "pipeline_components",
]
