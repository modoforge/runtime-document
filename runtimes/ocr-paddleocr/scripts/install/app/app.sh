#!/usr/bin/env bash

runtime_after_app() {
  if ! installer_is_image_mode; then
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True MODOFORGE_MODELS_DIR="${MODELS_ROOT}" \
      installer_python -m modoforge_ocr_paddleocr_runtime doctor
  fi
}
