#!/usr/bin/env bash
# MinerU extra dependency installation (vLLM on local CUDA; preinstalled in vLLM base image).

VLLM_VERSION="0.30.0"

runtime_install_extra_deps() {
  if ! installer_is_image_mode; then
    installer_python "${RUNTIME_DIR}/src/modoforge_document_mineru_runtime/host.py" || return $?
  fi
  if [[ "${PROFILE}" != "cuda" ]] || installer_is_base_provided vllm; then
    return 0
  fi
  if [[ "${CUDA_TAG}" == "cu130" ]]; then
    installer_pip install "vllm==${VLLM_VERSION}" || return $?
  else
    installer_pip install \
      --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_TAG}" \
      "vllm==${VLLM_VERSION}+${CUDA_TAG}" || return $?
  fi
}

runtime_after_deps() {
  if [[ "${PROFILE}" == "cuda" ]] && ! installer_is_image_mode; then
    installer_python "${RUNTIME_DEPS_HOOK_DIR}/cuda_build.py" "${CUDA_TAG}" || return $?
  fi
}
