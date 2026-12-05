"""Select the official Paddle wheel for the installer interpreter and CUDA tag."""

from importlib.metadata import PackageNotFoundError, distribution
import platform
import sys
import sysconfig


def wheel_url(tag: str, wheel_platform: str, python_tag: str) -> str:
    versions = {
        "cpu": {"linux_x86_64": "3.4.0", "linux_aarch64": "3.4.0", "macosx_11_0_arm64": "3.3.1"},
        "cu126": {"linux_x86_64": "3.3.1"},
        "cu129": {"linux_x86_64": "3.4.0"},
        "cu130": {"linux_x86_64": "3.4.0"},
    }
    version = versions.get(tag, {}).get(wheel_platform)
    if (tag, wheel_platform, python_tag) == ("cu129", "linux_aarch64", "cp312"):
        version = "3.3.1"
    if not version or python_tag not in ("cp310", "cp311", "cp312", "cp313"):
        raise ValueError(f"No supported Paddle wheel for {tag}, {wheel_platform}, {python_tag}")
    package = "paddlepaddle" if tag == "cpu" else "paddlepaddle-gpu"
    filename = (
        f"{package.replace('-', '_')}-{version}-{python_tag}-{python_tag}-{wheel_platform}.whl"
    )
    return f"https://paddle-whl.cdn.bcebos.com/stable/{tag}/{package}/{filename}"


if __name__ == "__main__":
    wheel_platform = sysconfig.get_platform().replace("-", "_")
    if sys.platform == "darwin" and platform.machine() == "arm64":
        wheel_platform = "macosx_11_0_arm64"
    try:
        tag = sys.argv[1]
        python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        url = wheel_url(tag, wheel_platform, python_tag)
        other_backend = "paddlepaddle-gpu" if tag == "cpu" else "paddlepaddle"
        try:
            distribution(other_backend)
        except PackageNotFoundError:
            pass
        else:
            sys.exit(f"{other_backend} already owns the paddle module in this environment")
        print(url)
    except ValueError as exc:
        sys.exit(str(exc))
