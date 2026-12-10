#!/usr/bin/env bash
# Install the PaddleOCR runtime.

set -euo pipefail

RUNTIME_NAME="ocr-paddleocr"
RUNTIME_PROFILES=(cpu cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu129"
RUNTIME_CUDA_TAGS=(cu126 cu129 cu130)

runtime_usage_extra() {
  echo "Linux system libraries (Debian/Ubuntu): libgl1 libglib2.0-0; ARM64 also needs libopenblas0-pthread"
}

RUNTIME_LAUNCHERS=(
  recognize recognize
  detect-video-text detect-video-text
  recognize-video recognize-video
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

runtime_install_dependencies() {
  install_paddle_backend "${VENV_PY}" "${CUDA_TAG:-cpu}" installer_venv_pip install || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" || return $?
  PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True MODOFORGE_MODELS_DIR="${MODELS_ROOT}" \
    "${VENV_PY}" -m modoforge_ocr_paddleocr_runtime doctor
}

source "$(dirname "$0")/install-paddle.sh"
RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
