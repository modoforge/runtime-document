#!/usr/bin/env bash
# Install the matching PaddlePaddle CPU or CUDA wheel for both local and image installs.

runtime_usage_extra() {
  echo "Linux system libraries (Debian/Ubuntu): libgl1 libglib2.0-0; ARM64 also needs libopenblas0-pthread"
}

runtime_install_extra_deps() {
  local tag="${CUDA_TAG:-cpu}"
  if installer_is_image_mode; then
    local expected_profile=cuda
    [[ "${tag}" != "cpu" ]] || expected_profile=cpu
    if [[ "${PROFILE}" != "${expected_profile}" ]]; then
      installer_error "PaddleOCR image profile ${PROFILE} conflicts with base tag ${tag}"
      return 64
    fi
    if [[ "$(uname -m)" == "aarch64" ]]; then
      installer_apt_runtime libopenblas0-pthread || return $?
    fi
  fi

  local wheel
  wheel="$(installer_python "${RUNTIME_DEPS_HOOK_DIR}/paddle_wheel.py" "${tag}")" || return $?
  if [[ "${tag}" != "cpu" ]] && installer_python "${RUNTIME_DEPS_HOOK_DIR}/check_paddle_origin.py" "${wheel}"; then
    installer_pip install --force-reinstall --no-deps "${wheel}" || return $?
  fi
  installer_pip install "${wheel}"
}
