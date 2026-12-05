# Install one Paddle backend using the caller's pip command and constraints.
install_paddle_backend() {
    local python="$1" tag="$2" wheel
    shift 2
    wheel="$("${python}" "${PACKAGE_ROOT}/scripts/paddle_wheel.py" "${tag}")" || return $?

    # pip can retain a different CUDA build with the same distribution version.
    if [[ "${tag}" != cpu ]] && "${python}" - "${wheel}" <<'PY'
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution

try:
    origin = distribution("paddlepaddle-gpu").read_text("direct_url.json")
except PackageNotFoundError:
    sys.exit(1)
sys.exit(1 if origin and json.loads(origin)["url"] == sys.argv[1] else 0)
PY
    then
        "$@" --force-reinstall --no-deps "${wheel}" || return $?
    fi
    "$@" "${wheel}"
}
