#!/usr/bin/env bash
# Install the MinerU runtime.

set -euo pipefail

RUNTIME_NAME="document-mineru"
RUNTIME_PROFILES=(cpu apple-silicon cuda)
RUNTIME_CUDA_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.11"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.14"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu129"
RUNTIME_CUDA_TAGS=(cu129 cu130)

RUNTIME_LAUNCHERS=(
  analyze analyze
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
)

# The cuda profile runs the language model with vLLM. A vLLM release pins one torch release,
# and each of its CUDA builds needs the torch packages built for the same CUDA version.
VLLM_VERSION="0.30.0"
VLLM_TORCH=("torch==2.13.0" "torchvision==0.28.0" "torchaudio==2.11.0")

runtime_install_dependencies() {
  "${VENV_PY}" "${PACKAGE_ROOT}/src/modoforge_document_mineru_runtime/host.py" || return $?
  installer_venv_pip install --upgrade pip wheel || return $?
  if [[ "${PROFILE}" != "cuda" ]]; then
    installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}" || return $?
    return 0
  fi
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "${VLLM_TORCH[@]}" || return $?
  if [[ "${CUDA_TAG}" == "cu130" ]]; then
    # PyPI carries the CUDA 13.0 build of vLLM.
    installer_venv_pip install "vllm==${VLLM_VERSION}" "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[vllm]" || return $?
  else
    installer_venv_pip install \
      --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_TAG}" \
      "vllm==${VLLM_VERSION}+${CUDA_TAG}" "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[vllm]" || return $?
  fi
  # A reused environment keeps wheels built for another CUDA version when their versions match.
  "${VENV_PY}" "${PACKAGE_ROOT}/scripts/cuda_build.py" "${CUDA_TAG}" || return $?
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"
