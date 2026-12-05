"""Host requirements of the prebuilt native packages MinerU depends on.

This file only uses the standard library: the installer runs it as a script before the
runtime package is installed.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path


MACOS_MINIMUM = 14
GLIBC_MINIMUM = (2, 28)
# mineru-llama-cpp is built for the x86-64-v3 instruction set.
X86_64_FEATURES = ("avx2", "fma", "bmi2", "f16c")


def host_problem() -> str | None:
    """Describe why this host cannot run MinerU, or return None when it can."""
    machine = platform.machine()
    if sys.platform == "darwin":
        release = platform.mac_ver()[0]
        if machine != "arm64" or int(release.partition(".")[0]) < MACOS_MINIMUM:
            return f"MinerU needs macOS {MACOS_MINIMUM} or newer on Apple Silicon"
        return None
    if sys.platform != "linux":
        return f"MinerU runtime does not support {sys.platform}"
    library, version = platform.libc_ver()
    if library != "glibc" or tuple(map(int, version.split("."))) < GLIBC_MINIMUM:
        return "MinerU needs glibc {}.{} or newer".format(*GLIBC_MINIMUM)
    if machine == "x86_64":
        missing = missing_cpu_features(Path("/proc/cpuinfo").read_text(encoding="utf-8"))
        if missing:
            return f"MinerU needs a CPU with {', '.join(missing)}"
    return None


def missing_cpu_features(cpuinfo: str) -> list[str]:
    lines = (line for line in cpuinfo.splitlines() if line.startswith("flags"))
    flags = next(lines, "").partition(":")[2].split()
    return [feature for feature in X86_64_FEATURES if feature not in flags]


if __name__ == "__main__":
    problem = host_problem()
    if problem:
        sys.exit(f"error: {problem}")
