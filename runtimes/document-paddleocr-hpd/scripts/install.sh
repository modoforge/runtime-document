#!/usr/bin/env bash
# Install the official HPD-Parsing runtime.

set -euo pipefail

RUNTIME_NAME="document-paddleocr-hpd"
RUNTIME_PROFILES=(cuda)
RUNTIME_CUDA_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.10"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu128"
RUNTIME_CUDA_TAGS=(cu128)

RUNTIME_LAUNCHERS=(
  analyze analyze
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

HPD_VLLM_WHEEL="https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/deploy/hpd_parsing/vllm-0.17.1+hpdparsing-cp38-abi3-manylinux_2_31_x86_64.whl"

runtime_install_dependencies() {
  if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    installer_error "HPD-Parsing requires Linux x86-64 with an NVIDIA CUDA 12.8+ driver"
    return 2
  fi
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install "${HPD_VLLM_WHEEL}" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
