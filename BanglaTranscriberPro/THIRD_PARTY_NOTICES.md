# Third-party notices and model licenses

This file is a release checklist and a record of the principal runtime
components. The precise packages, versions and license texts bundled by a
particular release must be regenerated and reviewed from that release's build
environment; do not assume this list is exhaustive.

## Principal Python dependencies

| Component | Purpose | License / source |
|---|---|---|
| faster-whisper | CTranslate2 Whisper inference | MIT — https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | CPU inference runtime | MIT — https://github.com/OpenNMT/CTranslate2 |
| huggingface-hub | Model downloads and cache | Apache-2.0 — https://github.com/huggingface/huggingface_hub |
| CustomTkinter | Desktop widgets | MIT — https://github.com/TomSchimansky/CustomTkinter |
| tkinterdnd2 | Optional native drag-and-drop | MIT — https://pypi.org/project/tkinterdnd2/ |
| python-docx | DOCX export | MIT — https://python-docx.readthedocs.io/ |
| cryptography | Ed25519 and authenticated encryption | Apache-2.0 / BSD-3-Clause — https://cryptography.io/ |
| platformdirs | Per-user application data paths | MIT — https://github.com/platformdirs/platformdirs |
| tqdm | Download progress reporting | MIT / MPL-2.0 — https://github.com/tqdm/tqdm |
| PyInstaller | Windows executable packaging (build-time) | GPL-2.0-or-later with bootloader exception — https://pyinstaller.org/ |

Optional backend dependencies such as Transformers, PyTorch, Accelerate and
Safetensors are not included in the standard customer build. Include and review
their license notices if you build with `--include-transformers`.

## Model weights

Models are downloaded separately and are not included in the application
installer. Review the exact model repository and commit revision before using
or redistributing weights:

- Mozilla.ai `whisper-large-v3-turbo-bn`: https://huggingface.co/mozilla-ai/whisper-large-v3-turbo-bn
- DeepDML `faster-whisper-large-v3-turbo-ct2`: https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2

The license of a code repository does not automatically settle the terms for
all weights, datasets, tokenizer artifacts or third-party components. Review
each repository's license and model card.

## FFmpeg

The FFmpeg binary is provided separately at `assets/ffmpeg.exe`. The Windows
build script resolves the **genuine** FFmpeg x64 executable from the Chocolatey
package install directory (`chocolatey\lib\ffmpeg\tools\bin\ffmpeg.exe`) and
never copies a Chocolatey shim stub from `chocolatey\bin\`; a shim depends on
Chocolatey being installed on the target machine and would break the portable
release. The license of the exact FFmpeg binary depends on how it was built and
which components were enabled. Keep its accompanying license and source-offer
obligations where applicable. Review https://ffmpeg.org/legal.html and the
output of `ffmpeg -L` before redistribution.

## Release-specific package manifest

Run `python scripts/generate_package_notices.py` in the exact release virtual
environment. It writes `THIRD_PARTY_PACKAGES.md` containing installed package
versions, licenses and project URLs. Review the generated file and package
license texts before shipping.
