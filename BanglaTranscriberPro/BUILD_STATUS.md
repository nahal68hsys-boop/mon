# BanglaTranscriber Pro — Paths 1–3 build status

## Delivered

- **Path 1 — Model-independent core:** model registry/catalog, backend contract,
  faster-whisper and optional Transformers adapters, single-resident model
  manager, Hugging Face download/validation, model preference and rollback,
  audio conversion, transcription, exports, offline Ed25519 license and trial.
- **Path 2 — Desktop UI:** CustomTkinter main window, optional TkinterDnD file
  drop plus file picker fallback, dynamic language/model selectors, Add Model
  dialog, download/refresh/rollback actions, activation dialog, background
  workers and UI event queue, editable output, copy and exports.
- **Path 3 — Windows release tooling:** PyInstaller onedir builder, FFmpeg
  resolution/copy, version metadata, TkDND PyInstaller hook, Inno Setup per-user
  installer, PowerShell build scripts, GitHub Actions Windows build, release
  source checker and dependency license inventory generator.

## Checks completed in this environment (Linux, Python 3.14)

- `python -m compileall -q .` — passed.
- `python scripts/verify_release.py` — passed.
- `python -m pytest -q` — **215 passed, 0 failed, 0 skipped**.
- Defects corrected since the prior snapshot:
  - **FFmpeg packaging:** `build_exe.py` validates the bundled `ffmpeg.exe` is a genuine Windows PE32+ x64 executable that runs `ffmpeg -version`; Chocolatey shim stubs under `chocolatey\bin\` are rejected; CI and `scripts/build_windows.ps1` source the genuine package binary from `chocolatey\lib\ffmpeg\tools\bin\ffmpeg.exe`.
  - **Trial registry fail-closed:** `DeviceIdMismatch`/`TrialStateCorrupt` in `_read_registry()` re-raise instead of returning absent/first-run.
  - **Audio conversion cancellation:** `convert_to_wav()` accepts `cancel_event`, launches FFmpeg via `Popen`, terminates/kills it on cancel, and removes the temporary output (no incomplete result exposed).
  - **First-run model download cancellation:** `ModelManager.load()`/`using_model()` forward `cancel_event` to `_ensure_model_files()` so download/preparation is cancellable and staging is cleaned on cancel.
  - **UI cancellation wiring:** `_on_license_activated()` exception path refreshes UI state; task-finished terminal events are deduplicated (`_finish_task` guards `if not self._busy`).
- UI and entry-point modules import successfully with their optional-dependency guards when CustomTkinter is not installed.

## Not yet verified

This execution environment is Linux and does not have CustomTkinter,
TkinterDnD2, faster-whisper or PyInstaller installed. Therefore these checks
have not been performed here:

1. Opening and visually exercising the live Windows GUI.
2. Actual Windows file drag-and-drop integration.
3. Real Hugging Face downloads and model loading/inference.
4. Real FFmpeg conversion with the final redistributed Windows binary.
5. PyInstaller Windows executable build and Inno Setup installer compilation.
6. DPAPI/Registry behavior and trial/license activation on clean Windows devices.
7. CPU/RAM benchmarking on the target 8 GB laptop.

The CI workflow is provided to run the Windows build when pushed to a GitHub
repository, but it has not been run from this workspace. The software should
not be described as commercially production-ready until the remaining Windows,
model, licensing and redistribution release gates in `PATH3_WINDOWS_RELEASE.md`
have passed.
