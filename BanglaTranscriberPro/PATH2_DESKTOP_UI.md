# Path 2 — Desktop UI and model management

## Delivered modules

- `ui/main_window.py`: CustomTkinter desktop UI, file picker, optional TkDND,
  model/language selector, worker thread, UI event queue, transcript editor,
  copy/export and entitlement status.
- `ui/model_dialog.py`: Register a Hugging Face model by repository ID,
  backend, revision and supported languages.
- `ui/download_dialog.py`: Progress window for model preparation.
- `ui/activation_dialog.py`: Device ID display/copy and offline activation.
- `main.py`: Application entry point with a user-visible startup error.

## UI-to-core integration

The UI only calls stable services: `ModelManager`, `Transcriber`,
`LicenseManager`, `TrialStore` and exporter functions. It does not import a
specific inference runtime. The selected model is always taken from the
registry and passed by ID to `Transcriber`; model downloads and inference are
run in background threads, while all Tk updates are delivered through a queue
and processed by `after()` on the UI thread.

TXT/DOCX exports use the user's currently edited text. SRT exports the latest
transcription segments to retain accurate segment timestamps; manual text edits
are not automatically time-aligned to subtitle segments.

## Run and test

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
python main.py
```

Drag-and-drop is optional. When TkDND initializes successfully, files can be
dropped onto the main window; the Browse button is always available as a
fallback.
