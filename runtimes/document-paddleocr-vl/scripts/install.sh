#!/usr/bin/env bash
# Install the PaddleOCR-VL document analysis runtime.

set -euo pipefail

RUNTIME_NAME="document-paddleocr-vl"
RUNTIME_PROFILES=(cpu apple-silicon cuda)
RUNTIME_CUDA_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu129)

RUNTIME_LAUNCHERS=(
  analyze analyze
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
)

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" == "cuda" ]]; then
    installer_venv_pip install "paddlepaddle-gpu>=3.2.1,<4" || return $?
  else
    installer_venv_pip install "paddlepaddle>=3.2.1,<4" || return $?
  fi
  installer_venv_pip install "${PACKAGE_ROOT}" || return $?
}

source "$(dirname "$0")/install-common.sh"
installer_main "$@"