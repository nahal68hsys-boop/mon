# BanglaTranscriber Pro

Windows-first, CPU-only desktop transcription application with an extensible,
model-independent ASR engine. The implementation is organized into three
paths so each layer can be tested independently.

## Path 1 — Model-independent core

- Model catalog in `model_catalog.json`, copied to
  `%LOCALAPPDATA%\BanglaTranscriberPro\model_catalog.json` on first run.
- Backend adapter contract in `core/backends/base_backend.py`.
- Built-in adapters: `faster_whisper` (CTranslate2) and optional
  `transformers_asr` (Transformers pipeline).
- Single-resident model manager, model download validation, model switching,
  preferences and last-version rollback.
- FFmpeg normalization, TXT/DOCX/SRT exporting, offline Ed25519 activation,
  and Windows trial tracking.

## Path 2 — Desktop UI and model management

Run the application after installing dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python main.py
```

The UI provides a file picker and optional drag-and-drop, Bangla/English
selection, model selection, Hugging Face model registration, model download and
validation, forced Hugging Face refresh, model rollback, background transcription, progress reporting,
editable transcript text, copy, and TXT/DOCX/SRT export.

The UI accepts any catalog model supporting the selected language. A new model
repository can be registered from **Add model** if an installed backend already
supports its format. A new inference architecture still requires one adapter
implementing `BaseASRBackend`.

### Model download and offline use

First-run model download requires an internet connection. Once the selected
model has been downloaded and validated, transcription can run offline. Model
weights are kept outside the application folder under:

```text
%LOCALAPPDATA%\BanglaTranscriberPro\models\
```

Models are deliberately not bundled in the installer. Each model has its own
license and may be several gigabytes in size. Do not redistribute a model until
you have reviewed its repository license and attribution requirements.

The built-in Bangla catalog entry is intentionally **local-only** (`repo_id` is
`null`) because the referenced Mozilla.ai source model is not a CTranslate2
repository. Before using that default entry, either place a converted CTranslate2
model in `%LOCALAPPDATA%\BanglaTranscriberPro\models\bn`, or convert it on a
separate model-preparation workstation:

```powershell
pip install -r requirements-conversion.txt
python tools/convert_hf_to_ct2.py `
  --model mozilla-ai/whisper-large-v3-turbo-bn `
  --output "$env:LOCALAPPDATA\BanglaTranscriberPro\models\bn" `
  --quantization int8
```

For customer distribution, a better long-term option is to host a converted
CTranslate2 model in a Hugging Face repository and update the model catalog's
`repo_id` and `revision`. Customers can then use **Download / Validate** or
select the model and transcribe; first-run downloading requires internet. Do not
register the original Transformers/Safetensors repository as `faster_whisper`
without converting it first.

### FFmpeg

Place a redistributable Windows `ffmpeg.exe` at `assets\ffmpeg.exe`, or install
FFmpeg and add it to `PATH`. The build script copies `ffmpeg.exe` from `PATH` if
it is not already in `assets`. Review the exact binary's license/build
configuration before commercial redistribution; FFmpeg can be built under
LGPL or GPL depending on enabled components. See `THIRD_PARTY_NOTICES.md` and
https://ffmpeg.org/legal.html.

## Path 3 — Windows packaging and release

From an elevated or ordinary PowerShell session, run:

```powershell
.\scripts\build_windows.ps1
```

Or manually, after installing dependencies and preparing FFmpeg:

```powershell
python scripts/verify_release.py
python -m pytest -q
python build_exe.py
```

The onedir application is written to `dist\BanglaTranscriberPro\`. If Inno
Setup 6 is installed, compile `installer\BanglaTranscriberPro.iss` to create a
per-user installer. The installer intentionally does not delete user data on
uninstall, so licenses, preferences, trial records and downloaded models remain
in LocalAppData. The user can remove that folder manually if they want to erase
all local application data.

GitHub Actions workflow `.github/workflows/windows-build.yml` runs tests and
produces a Windows x64 build artifact. It uses a hosted Windows runner and
installs FFmpeg for the build; do not treat the CI artifact as a signed release
until code signing and the exact FFmpeg license are reviewed.

## License key setup before commercial release

The app verifies offline lifetime licenses with Ed25519. The application must
contain only the Base64 public key. Keep the private signing key outside this
repository, source archives, and PyInstaller bundle. Generate/maintain the
private key using the admin key-generation tool and configure the matching
public key before building. Never place the private key in `config.py`.

A production customer build must not ship with the placeholder public key.
Validate a real activation and key generation on a clean Windows test device
before sale.

Generate the admin keypair once on a controlled machine (the private key is
passphrase-encrypted):

```powershell
python keygen_admin/generate_key.py --generate-keypair `
  --private-key-out admin_private.pem `
  --public-key-out public_key.b64
```

For a self-contained customer executable, put the Base64 public key from
`public_key.b64` into `config.LICENSE_PUBLIC_KEY_B64` before building. The
`BTP_LICENSE_PUBLIC_KEY_B64` environment variable is also supported at runtime,
but every customer Windows account would need that variable configured. Keep
`admin_private.pem` outside the repository and build environment. Issue a
device-bound key for a customer with:

```powershell
python keygen_admin/generate_key.py --device-id BTP-1234-ABCD-5678 `
  --private-key admin_private.pem
```

## Performance and platform limits

- Target: 64-bit Windows 10/11, Python 3.11/3.12 for source development.
- CPU-only default: faster-whisper / CTranslate2 with INT8.
- Only one model is loaded in RAM at a time; switching waits for current
  inference to finish and unloads the old model before loading the next.
- 8 GB RAM compatibility depends on the chosen model and other running apps.
  Large Transformer/PyTorch models may exceed this target even if the adapter
  is technically compatible.
- Offline trial tracking is tamper-resistant, not tamper-proof. An offline
  administrator can delete local state or restore system snapshots.
- This repository's automated tests do not replace Windows hardware tests,
  real-model inference tests, installer smoke tests, or code-signing validation.

## Tests

```powershell
python scripts/verify_release.py
python -m pytest -q
```

See `MODEL_INDEPENDENT_ARCHITECTURE.md` for adapter contracts and model catalog
examples. See `THIRD_PARTY_NOTICES.md` for notices that must be reviewed before
redistribution.
