"""Check that the installed torch and vLLM wheels were built for the requested CUDA tag."""

import sys


PACKAGES = ("torch", "torchvision", "torchaudio", "vllm")


def build_problems(tag: str, versions: dict[str, str]) -> list[str]:
    """Compare the build label of each version, such as 2.13.0+cu129, with the tag."""
    problems = []
    for package, version in versions.items():
        # PyPI's vLLM wheel is the CUDA 13.0 build and carries no label.
        label = "" if (package, tag) == ("vllm", "cu130") else tag
        if version.partition("+")[2] != label:
            problems.append(f"{package} {version} is not the {tag} build")
    return problems


if __name__ == "__main__":
    from importlib.metadata import version

    problems = build_problems(sys.argv[1], {package: version(package) for package in PACKAGES})
    if problems:
        sys.exit(
            "error: " + "; ".join(problems) + ". Remove the runtime environment and install again."
        )
