"""Check whether paddlepaddle-gpu is installed from a different direct wheel URL."""

import json
import sys
from importlib.metadata import PackageNotFoundError, distribution


def main(wheel_url: str) -> int:
    try:
        origin = distribution("paddlepaddle-gpu").read_text("direct_url.json")
    except PackageNotFoundError:
        return 1
    if origin and json.loads(origin).get("url") == wheel_url:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
