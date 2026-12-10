#!/usr/bin/env bash
# Install the RapidOCR ONNX Runtime CPU runtime.

set -euo pipefail

RUNTIME_NAME="ocr-rapidocr"
RUNTIME_PROFILES=(cpu apple-silicon)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"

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
  if [[ "${PROFILE}" == "apple-silicon" && "$(uname -s)-$(uname -m)" != "Darwin-arm64" ]]; then
    echo "apple-silicon profile requires macOS arm64" >&2
    return 2
  fi
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
