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
