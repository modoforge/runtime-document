#!/usr/bin/env bash

source "${PACKAGE_ROOT}/scripts/install-paddle.sh"

runtime_image_install_dependencies() {
    local tag="${MODOFORGE_BASE_CUDA_TAG}"
    local profile=cuda
    [[ "${tag}" != cpu ]] || profile=cpu
    if [[ "${IMAGE_PROFILE:-${profile}}" != "${profile}" ]]; then
        echo "PaddleOCR image profile ${IMAGE_PROFILE} conflicts with base tag ${tag}" >&2
        return 64
    fi
    # PaddleX imports the desktop OpenCV wheel when it creates the OCR pipeline.
    local -a libraries=(libgl1 libglib2.0-0)
    if [[ "$(uname -m)" == aarch64 ]]; then
        libraries+=(libopenblas0-pthread)
    fi
    image_apt_install_runtime "${libraries[@]}" || return $?
    install_paddle_backend "${IMAGE_PYTHON}" "${tag}" image_pip_install
}
