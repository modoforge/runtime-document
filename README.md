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
For example, run `bash runtimes/ocr-rapidocr/scripts/install.sh cpu` to install the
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

Local installers install the runtime and common sources into the selected
profile's environment. Image installers install both into the base image's
system Python with its existing constraints. Include the pinned `runtime-common/`
source in the image build context. With a runtime-directory context and a
Dockerfile that copies the whole context to `/opt/runtime`, stage the submodule's
`pyproject.toml` and `src/` under `runtime-common/` in that context. With a
repository-level context, copy those sources to `/opt/runtime-common/`
alongside the runtime at `/opt/runtime/`. The image installer also accepts
`MODOFORGE_RUNTIME_COMMON_ROOT` for a custom path.

Both installers consume source directories. The build backend generates the
installation metadata, including the CLI entry point and the runtime version.

Each runtime declares its dependencies and references `../../runtime-common`
from its own `pyproject.toml`. Run `uv sync --locked` in a runtime directory
with a `uv.lock` to reproduce its development environment. Use the runtime's
profile installer for deployment-specific dependency constraints.
Use the profile installer for MinerU development as well.
