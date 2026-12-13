# Document Parsing & OCR Runtimes

Each directory below contains an independently installable runtime, its CLI, model manifests and tests.

| Runtime | Main commands | Installer profiles |
| --- | --- | --- |
| [ocr-rapidocr](runtimes/ocr-rapidocr) | recognize, detect-video-text, recognize-video | cpu, apple-silicon |
| [ocr-paddleocr](runtimes/ocr-paddleocr) | recognize, detect-video-text, recognize-video | cpu, cuda |
| [document-paddleocr-structure](runtimes/document-paddleocr-structure) | analyze | cpu, cuda |
| [document-mineru](runtimes/document-mineru) | analyze | cpu, apple-silicon, cuda |
| [document-paddleocr-vl](runtimes/document-paddleocr-vl) | analyze | cpu, apple-silicon, cuda |
| [document-paddleocr-hpd](runtimes/document-paddleocr-hpd) | analyze | cuda (Linux x86-64) |
| [document-firered-ocr](runtimes/document-firered-ocr) | analyze | cuda |

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-document.git`.
For example, run `bash runtimes/ocr-rapidocr/scripts/install/install.sh cpu` to install the
RapidOCR CPU environment. Use the installed CLI's `--help` for its arguments.

For `ocr-paddleocr` and `ocr-rapidocr`, `recognize` and `recognize-video` enable
the 0/180-degree text-line classifier by default for PP-OCRv6. For PP-OCRv5
script recognizers (including those selected by a language hint), both runtimes
leave it off and warn on stderr if neither switch is supplied, since the
classifier can flip upright text. Pass `--use-textline-orientation` to correct
upside-down lines, or `--no-use-textline-orientation` to explicitly keep the
classifier off. This does not change PaddleOCR's whole-page orientation option
or either runtime's `detect-video-text` command.

## Shared source and installation

This repository pins one `runtime-common/` submodule. Run
`git submodule update --init` after cloning or changing branches. To upgrade
the shared code, update the submodule pointer and test the affected runtimes.

Local installers install both source projects into the selected profile's
environment. The image builder passes the pinned shared checkout as a
separate BuildKit context and installs both projects into the base Python.

Each runtime declares its dependencies and references `../../runtime-common`
from its own `pyproject.toml`. Run `uv sync --locked` in a runtime directory
with a `uv.lock` to reproduce its development environment. Use the runtime's
profile installer for deployment-specific dependency constraints.
Use the profile installer for MinerU and HPD-Parsing development as well.

## Runtime images

From this repository root, initialize the submodule and run the shared
builder with Python 3.11 or newer.

```bash
git submodule update --init runtime-common
python3 runtime-common/scripts/build_runtime_image.py --repo . --runtime ocr-rapidocr --profile cpu
docker run --rm ghcr.io/modoforge/ocr-rapidocr-runtime:cpu doctor
```

The builder selects the native Linux architecture when the variant supports it.
Use `--platform linux/amd64` or `--platform linux/arm64` to select a target.
Use `--dry-run` to inspect the command and the selected base image.

Video OCR decodes frames through PyAV. The CPU image includes the ONNX Runtime
system dependency `libgomp1`.

Image variants come from each runtime's `pyproject.toml`.
Validate local declarations with the first command. To also check compatibility
against a local checkout of the four base matrices, use the second command.
CI uses the latest main commit of `modoforge/runtime-base-images`.

```bash
python3 runtime-common/scripts/runtime_config.py check .
python3 runtime-common/scripts/runtime_config.py check . --base-images-dir ../runtime-base-images
```

Run **Build runtime image** from Actions with a runtime and profile. The
default run builds and checks a local image. To publish to GHCR, select
`main`, enable `publish` and leave `platform` empty to verify all declared
platforms. See [image publication](runtime-common/runtime-config.md#publishing-runtime-images)
for tags and permissions. CUDA inference needs a separate GPU smoke test.

MinerU and HPD-Parsing await compatible image bases. PaddleOCR CUDA variants await a matching CUDA base.
