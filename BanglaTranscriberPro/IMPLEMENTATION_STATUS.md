# Path 1 Implementation Status

## Completed
- Ed25519 licenses use a module-frozen, build-configured public-key trust anchor; the legacy runtime environment override cannot replace it.
- License payload checks reject malformed signatures, wrong product/edition/device, invalid timestamps, and non-integer or boolean version values.
- Trial use is reserved before inference, committed only after completed inference, and released on failure/cancellation.
- Trial reservations renew during long-running model downloads/inference; expired reservations recover after process interruption.
- AppData/Registry trial mirrors use monotonic generations so a stale copy cannot restore a released reservation or undo a committed usage count.
- Transformers ASR explicitly rejects CPU `int8` rather than silently reporting FP32 as INT8; Faster-Whisper INT8 remains supported.
- Model rollback restores model directories and the original catalog bytes after injected failures; interrupted rollback directories are preserved, not deleted.
- Independent verification: `python -m pytest -q` — **97 passed** (53 Path 1 + 44 Path 2); `python -m compileall -q .` — **PASS**.
- A separate in-memory Ed25519 production-path check confirmed activation/status verification works with a configured embedded public key and ignores runtime key overrides.

## Path 2 — Desktop UI and model management (Completed)

### Remediation fixes (independent review defects)
- `ui/main_window.py` — Security fail-closed: when hardware identity or security initialization fails, `Transcriber` is set to `None` (never `enforce_access=False`), transcription is disabled, and a clear security error is shown. Test-only dependency injection (`_test_transcriber`, `_test_license_manager`, `_test_trial_tracker`, `_test_device_id`) keeps Linux testing possible without silently bypassing production security.
- `ui/main_window.py` — Download/transcription cancellation: `_cancel_event` and `_current_task` tracked; cancellation shows an accurate info dialog; `_finish_task` restores UI state (cancel button disabled after task).
- `ui/model_dialog.py` — Compute type dropdown connected to internal state (`_on_compute_change`); backend switching updates valid compute options; `_validate_backend_compute` rejects `transformers_asr` + `int8` before submission; exact selected value is saved.
- `ui/download_dialog.py` — Added Cancel button and `cancel_callback`; window close treated as cancellation; partial downloads are never silently marked ready.
- `core/model_manager.py` — `prepare_model()` and `_ensure_model_files()` accept `cancel_event`; cancellation is checked during download and raises `ModelManagerError` (triggering staging cleanup, preserving the previous working model).

### Delivered modules
- `ui/main_window.py`: CustomTkinter desktop UI with file picker, optional TkDND drag-and-drop, model/language selector, background worker threads, UI event queue processed via `after()`, editable transcript editor, copy/export (TXT/DOCX/SRT), entitlement status display, cancellation.
- `ui/model_dialog.py`: Register a Hugging Face model by repository ID, backend, revision, compute type, and supported languages with input validation. Displays registered models and their status.
- `ui/download_dialog.py`: Non-blocking progress window for model preparation with determinate/indeterminate progress and cancellation.
- `ui/activation_dialog.py`: Offline Ed25519 license activation dialog with device ID copy and license key entry.
- `main.py`: Application entry point with user-visible startup error dialog.

### UI-to-core integration
- UI calls only stable services: `ModelManager`, `Transcriber`, `LicenseManager`, `TrialStore`, and exporter functions.
- No specific inference runtime imported by the UI; model selected by ID from registry and passed to `Transcriber`.
- Model downloads and inference run in background threads; all Tk updates delivered through a queue and processed by `after()` on the UI thread.
- TXT/DOCX exports use currently edited text; SRT exports latest transcription segments with original segment timing.

### New Path 2 tests (tests/test_path2_ui.py)
44 behavior-focused tests covering: main window security fail-closed behavior, security dependency injection, file validation, language selection, model list filtering, model registration + callback, backend compute-type validation, model preparation, download failure, model switching protection, background transcription, cancellation (transcription and download), UI thread safety, progress reporting, event processing and UI state restoration, trial entitlement, license integration, editable transcript, clipboard, TXT/DOCX/SRT export with accurate timestamps, download dialog cancellation, export button workflows.

## Remaining
- Replace `config.LICENSE_PUBLIC_KEY_B64` placeholder with the administrator-generated public key before issuing/activating customer licenses.

## Environment-Dependent / Not Verified
- Python 3.11/3.12 runtime verification: verified on Python 3.12.3.
- Windows-specific storage, hardware-ID, DPAPI, Registry, `msvcrt` cross-process locking, CIM/WMIC hardware ID, and Windows `spawn` behavior: **NOT VERIFIED** (review environment is Linux).
- Real Hugging Face model downloads and actual Faster-Whisper/Transformers inference with model weights: **NOT VERIFIED** (model/runtime weights are not installed; tests use mocks).
- Customer license issuance with the final production signing key: **NOT VERIFIED** (no production key was supplied or generated; source contains the deliberate public-key placeholder).
- GUI rendering on a physical display: **NOT VERIFIED** (headless Linux; CustomTkinter widget construction tested with mocks).
- Actual download cancellation against a live Hugging Face repository: **NOT VERIFIED** (no network/model weights; cancellation path tested with mocks).
