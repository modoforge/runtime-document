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

## Updating runtime-common

This repository pins its own revision of [runtime-common](https://github.com/modoforge/runtime-common).
After switching branches, run `git submodule update --init`. For shared changes,
develop on a branch in the submodule and merge the change upstream. Check out
the final upstream commit inside the submodule and run from this repository root:

```sh
python3.12 runtime-common/scripts/sync_packages.py .
python3.12 runtime-common/scripts/sync_packages.py . --check
```

Commit the updated submodule pointer, synchronized files and runtime adaptations
together. CI builds and installs each wheel separately, compares its CLI output
with its provider manifest and runs its test suite.
