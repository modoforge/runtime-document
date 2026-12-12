"""Check that files kept as one copy per runtime still agree."""

import sys
from pathlib import Path

# Files that must be identical in every listed runtime once each runtime's own
# package name is written as ``{package}``.
COPIES = (
    (
        ("document-paddleocr-structure", "document-paddleocr-vl", "ocr-paddleocr"),
        (
            "scripts/install/deps/paddle_wheel.py",
            "scripts/install/deps/check_paddle_origin.py",
            "scripts/install/deps/deps.sh",
        ),
    ),
    (
        ("ocr-paddleocr", "ocr-rapidocr"),
        tuple(
            f"src/{{package}}/commands/{name}.py"
            for name in ("recognize", "recognize_video", "detect_video_text", "inference")
        ),
    ),
    (("document-firered-ocr", "document-paddleocr-hpd"), ("src/{package}/input.py",)),
)


def main(root: Path) -> int:
    differences = []
    for runtimes, files in COPIES:
        for file in files:
            contents = {}
            for runtime in runtimes:
                package = f"modoforge_{runtime.replace('-', '_')}_runtime"
                path = root / "runtimes" / runtime / file.format(package=package)
                data = path.read_bytes()
                if "{package}" in file:
                    data = data.replace(package.encode(), b"{package}")
                contents[runtime] = data
            if len(set(contents.values())) != 1:
                differences.append(f"{file} differs between {', '.join(runtimes)}")
    for difference in differences:
        print(difference, file=sys.stderr)
    if not differences:
        print(f"{sum(len(files) for _runtimes, files in COPIES)} copied files agree")
    return 1 if differences else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[1]))
