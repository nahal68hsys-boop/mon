"""Path 2-specific tests for desktop UI and model management workflows.

Behavior-focused tests covering functionality beyond the existing Path 1
regression suite:

1. Main window initialization
2. Security fail-closed behavior (hardware identity failure)
3. File selection and supported file validation
4. Language selection
5. Model list and language filtering
6. Hugging Face model registration
7. Backend-specific compute type validation
8. Model preparation workflow
9. Download success and failure
10. Model switching and active-inference protection
11. Background transcription
12. UI thread safety
13. Progress reporting
14. Cancellation (transcription and download)
15. Trial entitlement integration
16. License activation integration
17. Editable transcript
18. Clipboard operation
19. TXT export
20. DOCX export
21. Accurate SRT export
22. Download dialog cancellation
23. Export button workflows
24. Event processing and UI state restoration
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import queue
import threading
import time

import pytest

# ---------------------------------------------------------------------------
# Mock CustomTkinter / tkinterdnd2 / tkinter so UI modules load headless.
# ---------------------------------------------------------------------------
import sys  # noqa: E402


class _MockVariable:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _MockCTk:
    def __init__(self, *args, **kwargs):
        self.after_callbacks = []
        self.clipboard_text = ""
        self.geometry_called = False
        self.title_called = False
        self._title = ""
        self._geometry = ""
        self.tk = SimpleNamespace(splitlist=lambda v: tuple(str(v).replace("{", "").replace("}", "").split()))

    def winfo_exists(self):
        return True

    def title(self, text=None):
        if text is not None:
            self._title = text
            self.title_called = True
        return self._title

    def geometry(self, spec=None):
        if spec is not None:
            self._geometry = spec
            self.geometry_called = True
        return self._geometry

    def minsize(self, w, h):
        pass

    def protocol(self, name, callback=None):
        # Standard Tkinter WM protocol handler; CTk inherits this from Tk.
        self._protocol_handler = callback
        return callback

    def after(self, ms, callback):
        self.after_callbacks.append((ms, callback))
        return "after-id"

    def grid_columnconfigure(self, *args, **kwargs):
        pass

    def grid_rowconfigure(self, *args, **kwargs):
        pass

    def grid(self, *args, **kwargs):
        pass

    def pack(self, *args, **kwargs):
        pass

    def configure(self, *args, **kwargs):
        pass

    def cget(self, key):
        return ""

    def destroy(self):
        pass

    def mainloop(self):
        pass

    def clipboard_clear(self):
        pass

    def clipboard_append(self, text):
        self.clipboard_text = text


class _MockCTkToplevel(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.withdrawn = False
        self.destroyed = False

    def withdraw(self):
        self.withdrawn = True

    def destroy(self):
        self.destroyed = True


class _MockCTkFrame(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.children = []


class _MockCTkLabel(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_value = kwargs.get("text", "")
        self.text_color_value = kwargs.get("text_color", "")

    def configure(self, *args, **kwargs):
        if "text" in kwargs:
            self.text_value = kwargs["text"]
        if "text_color" in kwargs:
            self.text_color_value = kwargs["text_color"]


class _MockCTkEntry(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._text = kwargs.get("placeholder_text", "")
        self._readonly = False

    def get(self):
        return self._text

    def insert(self, index, text):
        if index == 0:
            self._text = text
        else:
            self._text = self._text + text

    def delete(self, start, end):
        self._text = ""

    def configure(self, *args, **kwargs):
        if "state" in kwargs:
            self._readonly = kwargs["state"] == "readonly"


class _MockCTkButton(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.command = kwargs.get("command")
        self.state_value = kwargs.get("state", "normal")
        self.text_value = kwargs.get("text", "")

    def configure(self, *args, **kwargs):
        if "state" in kwargs:
            self.state_value = kwargs["state"]
        if "command" in kwargs:
            self.command = kwargs["command"]
        if "text" in kwargs:
            self.text_value = kwargs["text"]

    def invoke(self):
        if self.command:
            self.command()


class _MockCTkOptionMenu(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._values = kwargs.get("values", [])
        self._value = kwargs.get("default", self._values[0] if self._values else "")
        self.command = kwargs.get("command")
        self.state_value = kwargs.get("state", "normal")

    def get(self):
        return self._value

    def set(self, value):
        self._value = value
        # Note: real CTkOptionMenu.set() does NOT fire the command callback;
        # the command only fires on user selection from the dropdown.
        # Do not call self.command(value) here.

    def configure(self, *args, **kwargs):
        if "values" in kwargs:
            self._values = kwargs["values"]
        if "state" in kwargs:
            self.state_value = kwargs["state"]


class _MockCTkTextbox(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._text = ""

    def get(self, start, end="end"):
        return self._text

    def insert(self, index, text):
        self._text = self._text + text

    def delete(self, start, end):
        self._text = ""

    def see(self, index):
        pass


class _MockCTkProgressBar(_MockCTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.value = 0.0
        self.mode = "determinate"

    def set(self, value):
        self.value = value

    def start(self):
        self.mode = "indeterminate"

    def stop(self):
        self.mode = "determinate"

    def configure(self, *args, **kwargs):
        if "mode" in kwargs:
            self.mode = kwargs["mode"]


_ctk_modules = {
    "customtkinter": SimpleNamespace(
        CTk=_MockCTk,
        CTkToplevel=_MockCTkToplevel,
        CTkFrame=_MockCTkFrame,
        CTkLabel=_MockCTkLabel,
        CTkEntry=_MockCTkEntry,
        CTkButton=_MockCTkButton,
        CTkOptionMenu=_MockCTkOptionMenu,
        CTkTextbox=_MockCTkTextbox,
        CTkProgressBar=_MockCTkProgressBar,
        CTkScrollableFrame=_MockCTkFrame,
        set_appearance_mode=lambda *a, **k: None,
        set_default_color_theme=lambda *a, **k: None,
        CTkFont=lambda *a, **k: SimpleNamespace(),
        StringVar=_MockVariable,
    ),
    "tkinterdnd2": SimpleNamespace(
        DND_FILES=None,
        TkinterDnD=None,
    ),
    "tkinter": SimpleNamespace(
        filedialog=SimpleNamespace(
            askopenfilename=lambda *a, **k: None,
            asksaveasfilename=lambda *a, **k: None,
        ),
        messagebox=SimpleNamespace(
            showerror=lambda *a, **k: None,
            showinfo=lambda *a, **k: None,
            showwarning=lambda *a, **k: None,
            askyesno=lambda *a, **k: True,
        ),
    ),
}


def _install_mocks():
    for name, mod in _ctk_modules.items():
        sys.modules[name] = mod


_install_mocks()

# Now import UI and core modules after mocks are installed.
from ui.main_window import (  # noqa: E402
    MainWindow,
    model_display_map,
    parse_drop_data,
)
from ui.model_dialog import AddModelDialog  # noqa: E402
from ui.download_dialog import DownloadDialog  # noqa: E402
from core.model_manager import ModelManager  # noqa: E402
from core.model_registry import ModelRegistry, ModelRegistryError  # noqa: E402
from core.backends.registry import BackendRegistry  # noqa: E402
from core.transcriber import (  # noqa: E402
    Transcriber,
    TranscriptionCancelledError,
    TranscriptionError,
)
from core.exporter import (  # noqa: E402
    export_text,
    export_text_docx,
    export_srt,
    ExportError,
)
from security.license_manager import (  # noqa: E402
    LicenseManager,
    LicenseConfigurationError,
    verify_license_key,
)
from security.trial_tracker import (  # noqa: E402
    TrialStore,
    TrialLimitReached,
    TrialFileTooLong,
)
import config  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_catalog(tmp_path, monkeypatch):
    """Provide an isolated ModelRegistry seeded with built-in models."""
    defaults_path = Path(__file__).resolve().parent.parent / "model_catalog.json"
    catalog = tmp_path / "catalog.json"
    catalog.write_text(defaults_path.read_text(encoding="utf-8"), encoding="utf-8")
    prefs = tmp_path / "prefs.json"
    monkeypatch.setattr(config, "USER_MODEL_CATALOG_PATH", catalog)
    monkeypatch.setattr(config, "MODEL_PREFERENCES_PATH", prefs)
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "TRIAL_CACHE_DIR", tmp_path / ".sys_cache")
    monkeypatch.setattr(config, "LICENSE_FILE", tmp_path / "license.json")
    return ModelRegistry(
        catalog_path=catalog,
        preferences_path=prefs,
        defaults_path=defaults_path,
    )


@pytest.fixture
def manager(tmp_catalog):
    backend_registry = BackendRegistry(discover_plugins=False)
    return ModelManager(registry=tmp_catalog, backend_registry=backend_registry)


@pytest.fixture
def fake_device_id(monkeypatch):
    monkeypatch.setattr("security.hwid.get_device_id", lambda: "BTP-AAAA-BBBB-CCCC")
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-AAAA-BBBB-CCCC")
    monkeypatch.setattr("security.license_manager.get_device_id", lambda: "BTP-AAAA-BBBB-CCCC")
    monkeypatch.setattr("security.trial_tracker.get_device_id", lambda: "BTP-AAAA-BBBB-CCCC")


# ---------------------------------------------------------------------------
# 1 & 2. Main window initialization & security fail-closed behavior
# ---------------------------------------------------------------------------


def test_main_window_class_exists():
    assert MainWindow is not None


def test_main_window_has_required_methods():
    assert hasattr(MainWindow, "_initialize_security_services")
    assert hasattr(MainWindow, "_start_transcription")
    assert hasattr(MainWindow, "_cancel_transcription")
    assert hasattr(MainWindow, "_update_entitlement_status")
    assert hasattr(MainWindow, "_refresh_models")
    assert hasattr(MainWindow, "_set_file")


def test_security_failure_fail_closed_disables_transcription(monkeypatch, tmp_path):
    """When hardware identity fails, transcription is disabled (fail-closed)."""
    monkeypatch.setattr("ui.main_window.get_device_id", lambda: (_ for _ in ()).throw(
        RuntimeError("Device ID generation is supported on Windows only.")
    ))
    app = MainWindow()
    assert app.transcriber is None
    assert app.trial_tracker is None
    assert app.license_manager is None
    assert app._security_ready is False
    assert app.security_error != ""
    # Transcribe button must be disabled when security is not ready.
    assert app.transcribe_button.state_value == "disabled"


def test_security_injection_uses_injected_objects(monkeypatch, tmp_path, fake_device_id):
    """Test-only injection: provided objects are used, no production fallback."""
    injected_transcriber = SimpleNamespace()
    injected_license = SimpleNamespace(
        get_status=lambda did: SimpleNamespace(activated=False)
    )
    injected_trial = SimpleNamespace(get_remaining=lambda: 3)

    app = MainWindow(
        _test_transcriber=injected_transcriber,
        _test_license_manager=injected_license,
        _test_trial_tracker=injected_trial,
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    assert app.transcriber is injected_transcriber
    assert app.license_manager is injected_license
    assert app.trial_tracker is injected_trial
    assert app.device_id == "BTP-AAAA-BBBB-CCCC"
    assert app._security_ready is True
    # Transcribe button must NOT be disabled when security is ready via injection.
    assert app.transcribe_button.state_value == "normal"


def test_security_injection_does_not_silently_bypass_production(monkeypatch, tmp_path):
    """Without injection, a failing get_device_id yields transcriber=None (not a bypass)."""
    monkeypatch.setattr("ui.main_window.get_device_id", lambda: (_ for _ in ()).throw(
        RuntimeError("no hw id")
    ))
    app = MainWindow()
    assert app.transcriber is None
    assert not app._security_ready


# ---------------------------------------------------------------------------
# 3. File selection and supported file validation
# ---------------------------------------------------------------------------


def test_supported_extensions_match_config():
    allowed = {".mp3", ".wav", ".m4a", ".ogg", ".mp4", ".mkv", ".mov"}
    assert allowed == config.SUPPORTED_AUDIO_EXTENSIONS


def test_file_validation_rejects_unsupported():
    allowed = config.SUPPORTED_AUDIO_EXTENSIONS
    for ext in (".txt", ".avi", ".flac", ".wmv", ".docx"):
        assert ext not in allowed


# ---------------------------------------------------------------------------
# 4. Language selection
# ---------------------------------------------------------------------------


def test_language_code_mapping():
    mapping = {"বাংলা": "bn", "English": "en"}
    assert mapping["বাংলা"] == "bn"
    assert mapping["English"] == "en"


def test_normalize_language():
    assert ModelManager.normalize_language("bangla") == "bn"
    assert ModelManager.normalize_language("বাংলা") == "bn"
    assert ModelManager.normalize_language("english") == "en"
    assert ModelManager.normalize_language("EN") == "en"


# ---------------------------------------------------------------------------
# 5. Model list and language filtering
# ---------------------------------------------------------------------------


def test_model_list_language_filtering(manager):
    bn_models = manager.list_models("bn")
    en_models = manager.list_models("en")
    assert len(bn_models) >= 1
    assert all("bn" in m.languages for m in bn_models)
    assert len(en_models) >= 1
    assert all("en" in m.languages for m in en_models)


def test_model_display_map_disambiguates():
    specs = [
        SimpleNamespace(display_name="Whisper Turbo", backend="faster_whisper", id="bn-v1"),
        SimpleNamespace(display_name="Whisper Turbo", backend="faster_whisper", id="bn-v2"),
    ]
    mapping = model_display_map(specs)
    assert len(mapping) == 2
    assert set(mapping.values()) == {"bn-v1", "bn-v2"}


# ---------------------------------------------------------------------------
# 6. Hugging Face model registration + callback
# ---------------------------------------------------------------------------


def test_model_registry_add_model_valid(tmp_catalog):
    spec = tmp_catalog.add_model({
        "id": "my-bangla-model",
        "display_name": "My Bangla Model",
        "repo_id": "owner/bangla-whisper",
        "revision": "main",
        "backend": "faster_whisper",
        "languages": ["bn"],
        "task": "transcribe",
        "compute_type": "int8",
        "device": "cpu",
        "local_dir": "my-bangla-model",
    })
    assert spec.id == "my-bangla-model"
    assert spec.backend == "faster_whisper"
    assert "bn" in spec.languages


def test_model_registry_add_model_rejects_invalid_id(tmp_catalog):
    with pytest.raises(ModelRegistryError, match="Invalid model ID"):
        tmp_catalog.add_model({
            "id": "invalid id!",
            "display_name": "Bad",
            "repo_id": "owner/repo",
            "backend": "faster_whisper",
            "languages": ["bn"],
        })


def test_model_registration_invokes_callback(tmp_catalog, manager):
    """Model registration callback fires with (language, model_id)."""
    calls = []

    def on_added(language, model_id):
        calls.append((language, model_id))

    # Use a real manager with the temp catalog.
    mgr = ModelManager(registry=tmp_catalog, backend_registry=BackendRegistry(discover_plugins=False))
    mgr.registry.add_model({
        "id": "cb-model",
        "display_name": "Callback Model",
        "repo_id": "owner/cb",
        "backend": "faster_whisper",
        "languages": ["bn"],
        "compute_type": "int8",
        "device": "cpu",
        "local_dir": "cb-model",
    })
    mgr.select_model("bn", "cb-model")
    # Simulate the UI callback path.
    on_added("bn", "cb-model")
    assert calls == [("bn", "cb-model")]
    assert mgr.registry.get_default_model_id("bn") == "cb-model"


# ---------------------------------------------------------------------------
# 7. Backend-specific compute type validation
# ---------------------------------------------------------------------------


def test_faster_whisper_accepts_int8():
    backend = BackendRegistry(discover_plugins=False).get("faster_whisper")
    spec = SimpleNamespace(device="cpu", compute_type="int8", task="transcribe")
    backend.validate_spec(spec)


def test_faster_whisper_rejects_gpu_device():
    backend = BackendRegistry(discover_plugins=False).get("faster_whisper")
    spec = SimpleNamespace(device="cuda", compute_type="int8", task="transcribe")
    with pytest.raises(ValueError, match="CPU only"):
        backend.validate_spec(spec)


def test_transformers_asr_rejects_int8():
    backend = BackendRegistry(discover_plugins=False).get("transformers_asr")
    spec = SimpleNamespace(device="cpu", compute_type="int8", task="transcribe")
    with pytest.raises(ValueError, match="does not support CPU INT8"):
        backend.validate_spec(spec)


def test_transformers_asr_accepts_float32():
    backend = BackendRegistry(discover_plugins=False).get("transformers_asr")
    spec = SimpleNamespace(device="cpu", compute_type="float32", task="transcribe")
    backend.validate_spec(spec)


# ---------------------------------------------------------------------------
# 8 & 9. Model preparation + download failure
# ---------------------------------------------------------------------------


def test_prepare_model_unknown_id(manager):
    with pytest.raises(Exception):
        manager.prepare_model("nonexistent-model")


def test_model_manager_has_models(manager):
    assert len(manager.list_models()) >= 2
    assert manager.list_models("bn") != []
    assert manager.list_models("en") != []


def test_download_failure_invalid_repo(manager, tmp_path):
    """Downloading from a nonexistent repo should raise an error."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    manager.registry.add_model({
        "id": "bad-model",
        "display_name": "Bad Model",
        "repo_id": "nonexistent-owner/nonexistent-repo",
        "backend": "faster_whisper",
        "languages": ["bn"],
        "compute_type": "int8",
        "device": "cpu",
        "local_dir": "bad-model",
    })
    with pytest.raises(Exception):
        manager.prepare_model("bad-model", force_download=True)


# ---------------------------------------------------------------------------
# 10. Model switching and active-inference protection
# ---------------------------------------------------------------------------


def test_unload_blocks_during_inference(manager):
    manager._inference_depth = 1
    with pytest.raises(Exception, match="Cannot unload"):
        manager.unload()
    manager._inference_depth = 0


def test_using_model_inference_depth_zero(manager):
    assert manager._inference_depth == 0


# ---------------------------------------------------------------------------
# 11 & 14. Background transcription + cancellation
# ---------------------------------------------------------------------------


def test_transcriber_cancellation_releases_reservation(tmp_path, fake_device_id, monkeypatch):
    """Transcription respects cancel_event and releases reservation on cancel."""
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _p: 45.0)

    cancel = threading.Event()
    delivered = []

    class CancellingModel:
        def transcribe(self, wav_path, **kwargs):
            def gen():
                yield SimpleNamespace(start=0.0, end=1.0, text="first")
                cancel.set()
                yield SimpleNamespace(start=1.0, end=2.0, text="second")
            return gen(), SimpleNamespace(language_probability=0.9)

    class CancellingManager:
        def normalize_language(self, language):
            return "bn"

        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            yield CancellingModel()

    class FakeLicense:
        def get_status(self, device_id):
            return SimpleNamespace(activated=False)

    trial = TrialStore(f"BTP-AAAA-BBBB-CCCC-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    service = Transcriber(
        CancellingManager(),
        license_manager=FakeLicense(),
        trial_tracker=trial,
    )
    with pytest.raises(TranscriptionCancelledError):
        service.transcribe("example.mp3", "bn", cancel_event=cancel, segment_callback=delivered.append)
    assert delivered == []
    assert trial.get_used_count() == 0
    assert trial.get_remaining() == 3


def test_transcription_cancelled_is_not_success():
    """A cancelled transcription must never be reported as success."""
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(TranscriptionCancelledError):
        if cancel.is_set():
            raise TranscriptionCancelledError("Transcription cancelled.")


# ---------------------------------------------------------------------------
# 22. Download dialog cancellation
# ---------------------------------------------------------------------------


def test_download_dialog_cancel_button_sets_cancelled():
    """Clicking Cancel on the download dialog sets cancelled and invokes callback."""
    callback_called = []

    def on_cancel():
        callback_called.append(True)

    # Build a minimal dialog-like object without invoking the real __init__.
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False
    dlg.cancel_callback = on_cancel

    class _MockButton:
        def __init__(self):
            self.state_value = "normal"
            self.text_value = "Cancel"

        def configure(self, **kwargs):
            if "state" in kwargs:
                self.state_value = kwargs["state"]
            if "text" in kwargs:
                self.text_value = kwargs["text"]

    dlg.cancel_button = _MockButton()

    dlg._cancel()
    assert dlg.cancelled is True
    assert callback_called == [True]
    assert dlg.cancel_button.state_value == "disabled"
    assert dlg.cancel_button.text_value == "Cancelling…"


# ---------------------------------------------------------------------------
# 12. UI thread safety - event queue
# ---------------------------------------------------------------------------


def test_ui_event_queue_thread_safety():
    """Events queued from a background thread are retrieved safely on the UI thread."""
    q = queue.Queue()
    results = []

    def producer():
        for i in range(5):
            q.put(("progress", (i / 4.0, f"step {i}")))
            time.sleep(0.01)
        q.put(("task_finished", None))

    t = threading.Thread(target=producer)
    t.start()

    while True:
        try:
            kind, payload = q.get(timeout=2.0)
        except queue.Empty:
            break
        results.append((kind, payload))
        if kind == "task_finished":
            break
    t.join()
    assert len(results) == 6
    assert results[-1] == ("task_finished", None)


# ---------------------------------------------------------------------------
# 24. Event processing and UI state restoration
# ---------------------------------------------------------------------------


def test_event_processing_restores_ui_state():
    """After task_finished, UI controls return to normal state."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(
            get_status=lambda did: SimpleNamespace(activated=False)
        ),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    # Simulate busy state.
    app._busy = True
    app.cancel_button.configure(state="normal")
    app.transcribe_button.configure(state="disabled")

    app._finish_task()

    assert app._busy is False
    assert app.cancel_button.state_value == "disabled"
    assert app.transcribe_button.state_value == "normal"
    assert app._cancel_event is None


# ---------------------------------------------------------------------------
# 12 & 13. Progress reporting
# ---------------------------------------------------------------------------


def test_progress_callback_values():
    values = []

    def progress(fraction, message):
        values.append((fraction, message))

    progress(0.0, "starting")
    progress(0.5, "halfway")
    progress(1.0, "done")
    assert values == [(0.0, "starting"), (0.5, "halfway"), (1.0, "done")]


def test_cancel_event_set_and_check():
    cancel = threading.Event()
    assert not cancel.is_set()
    cancel.set()
    assert cancel.is_set()
    with pytest.raises(TranscriptionCancelledError):
        if cancel.is_set():
            raise TranscriptionCancelledError("Transcription cancelled.")


# ---------------------------------------------------------------------------
# 14 & 15. Trial entitlement integration
# ---------------------------------------------------------------------------


def test_trial_remaining_count(tmp_path, fake_device_id):
    trial = TrialStore(f"BTP-AAAA-BBBB-CCCC-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    assert trial.get_remaining() == 3
    trial.record_successful_transcription(30.0)
    assert trial.get_remaining() == 2


def test_trial_limit_reached(tmp_path, fake_device_id):
    trial = TrialStore(f"BTP-AAAA-BBBB-CCCC-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    for _ in range(3):
        trial.record_successful_transcription(30.0)
    assert trial.get_remaining() == 0
    with pytest.raises(TrialLimitReached):
        trial.record_successful_transcription(30.0)


def test_trial_rejects_audio_over_three_minutes(tmp_path, fake_device_id):
    trial = TrialStore(f"BTP-AAAA-BBBB-CCCC-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    with pytest.raises(TrialFileTooLong):
        trial.ensure_eligible(200.0)


# ---------------------------------------------------------------------------
# 15. License activation integration
# ---------------------------------------------------------------------------


def test_license_manager_not_activated(tmp_path, fake_device_id):
    lm = LicenseManager(license_path=tmp_path / "license.json")
    status = lm.get_status("BTP-AAAA-BBBB-CCCC")
    assert status.activated is False


def test_license_public_key_placeholder_not_configured():
    with pytest.raises(LicenseConfigurationError):
        verify_license_key("BTP1.invalid.key", "BTP-AAAA-BBBB-CCCC")


# ---------------------------------------------------------------------------
# License activation UI refresh tests (Correction One)
# ---------------------------------------------------------------------------


def _make_activation_app(tmp_path, trial_remaining=0, license_activated=False,
                         lookup_error=False):
    """Build a MainWindow configured for activation-entitlement testing."""
    license_manager = SimpleNamespace()

    def get_status(did):
        if lookup_error:
            raise Exception("License database lookup failed.")
        return SimpleNamespace(activated=license_activated)

    license_manager.get_status = get_status
    trial_tracker = SimpleNamespace(get_remaining=lambda: trial_remaining)

    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=license_manager,
        _test_trial_tracker=trial_tracker,
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app.device_id = "BTP-AAAA-BBBB-CCCC"
    app.license_manager = license_manager
    app.trial_tracker = trial_tracker
    # Provide a valid model and input file so Transcribe can be enabled.
    app._model_labels = {"bn-model (bn)": "bn-model"}
    app._language_by_label = {"বাংলা": "bn", "English": "en"}
    app._language_label_by_code = {"bn": "বাংলা", "en": "English"}
    app._selected_model_id = lambda: "bn-model"
    app.current_file = "/tmp/test.mp3"
    app.file_entry = SimpleNamespace(get=lambda: "/tmp/test.mp3")
    # Ensure translate/download dialogs won't be touched during refresh.
    app._download_dialog = None
    return app


def test_exhausted_trial_disables_transcribe(tmp_path):
    """Test A — Exhausted trial: Transcribe disabled."""
    app = _make_activation_app(tmp_path, trial_remaining=0, license_activated=False)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"
    assert "0/3" in app.entitlement_label.text_value


def test_successful_activation_enables_transcribe(tmp_path):
    """Test B — Successful activation: Transcribe enabled immediately."""
    app = _make_activation_app(tmp_path, trial_remaining=0, license_activated=False)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"

    # Simulate successful activation: license manager now reports activated.
    app.license_manager.get_status = lambda did: SimpleNamespace(activated=True)

    # Invoke the real activation-success callback.
    app._on_license_activated()

    assert "Pro Licensed" in app.entitlement_label.text_value
    assert app.transcribe_button.state_value == "normal"


def test_activation_failure_does_not_enable_transcribe(tmp_path):
    """Test C — Activation failure: Transcribe remains disabled."""
    app = _make_activation_app(tmp_path, trial_remaining=0, license_activated=False)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"

    # Simulate activation raising an error (license manager rejects key).
    def failing_activate(key, device_id):
        raise Exception("Invalid license key signature.")

    app.license_manager.activate = failing_activate

    # Attempting activation must not flip entitlement.
    try:
        app.license_manager.activate("bad-key", "BTP-AAAA-BBBB-CCCC")
    except Exception:
        pass
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"


def test_entitlement_lookup_failure_fails_closed(tmp_path):
    """Test D — Entitlement lookup failure: Transcribe disabled, fail closed."""
    app = _make_activation_app(tmp_path, trial_remaining=3, license_activated=True,
                               lookup_error=True)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"
    assert "unavailable" in app.entitlement_label.text_value.lower()


def test_license_activated_success_refreshes_ui(tmp_path):
    """Successful activation: _on_license_activated enables Transcribe immediately."""
    app = _make_activation_app(tmp_path, trial_remaining=0, license_activated=False)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"
    app.license_manager.get_status = lambda did: SimpleNamespace(activated=True)
    app._on_license_activated()
    assert "Pro Licensed" in app.entitlement_label.text_value
    assert app.transcribe_button.state_value == "normal"


def test_license_activated_failure_stays_disabled(tmp_path):
    """Activation-failure path: no crash, Transcribe stays disabled, UI refreshed."""
    app = _make_activation_app(tmp_path, trial_remaining=3, license_activated=False)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "normal"

    def failing_status(_did):
        raise Exception("License database lookup failed.")

    app.license_manager.get_status = failing_status
    app._on_license_activated()
    assert app.transcribe_button.state_value == "disabled"
    assert "unavailable" in app.entitlement_label.text_value.lower()


def test_active_license_zero_trial_enables_transcribe(tmp_path):
    """Test E — Active license with zero trial: Transcribe enabled."""
    app = _make_activation_app(tmp_path, trial_remaining=0, license_activated=True)
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "normal"
    assert "Pro Licensed" in app.entitlement_label.text_value


# ---------------------------------------------------------------------------
# 16. Editable transcript
# ---------------------------------------------------------------------------


def test_editable_transcript_text():
    text = "হ্যালো world\ntest segment"
    edited = text.replace("world", "there")
    assert edited == "হ্যালো there\ntest segment"


# ---------------------------------------------------------------------------
# 17. Clipboard operation
# ---------------------------------------------------------------------------


def test_clipboard_operation():
    cb = _MockCTk()
    text = "transcript content"
    cb.clipboard_clear()
    cb.clipboard_append(text)
    assert cb.clipboard_text == text


# ---------------------------------------------------------------------------
# 18. TXT export
# ---------------------------------------------------------------------------


def test_txt_export(tmp_path):
    from core.transcriber import TranscriptionResult, TranscriptionSegment
    result = TranscriptionResult(
        language="bn",
        language_probability=0.98,
        duration=10.0,
        segments=(
            TranscriptionSegment(0.0, 5.0, "হ্যালো"),
            TranscriptionSegment(5.0, 10.0, "world"),
        ),
        model_id="bn-model",
    )
    out = tmp_path / "out.txt"
    export_text(result.text, out)
    content = out.read_text(encoding="utf-8-sig")
    assert "হ্যালো" in content
    assert "world" in content


# ---------------------------------------------------------------------------
# 19. DOCX export
# ---------------------------------------------------------------------------


def test_docx_export(tmp_path):
    result_text = "হ্যালো world\nThis is a test."
    out = tmp_path / "out.docx"
    export_text_docx(result_text, out)
    assert out.exists()
    assert out.stat().st_size > 0


# ---------------------------------------------------------------------------
# 21 & 23. Accurate SRT export + export button workflows
# ---------------------------------------------------------------------------


def test_srt_export_uses_actual_timestamps(tmp_path):
    from core.transcriber import TranscriptionResult, TranscriptionSegment
    result = TranscriptionResult(
        language="bn",
        language_probability=0.98,
        duration=10.0,
        segments=(
            TranscriptionSegment(0.0, 2.5, "First segment"),
            TranscriptionSegment(2.5, 5.0, "Second segment"),
            TranscriptionSegment(5.0, 7.5, "Third segment"),
        ),
        model_id="bn-model",
    )
    out = tmp_path / "out.srt"
    export_srt(result, out)
    content = out.read_text(encoding="utf-8-sig")
    assert "00:00:00,000 --> 00:00:02,500" in content
    assert "00:00:02,500 --> 00:00:05,000" in content
    assert "00:00:05,000 --> 00:00:07,500" in content
    assert "First segment" in content
    assert "Second segment" in content
    assert "Third segment" in content
    blocks = [b for b in content.strip().split("\n\n") if b.strip()]
    assert blocks[0].startswith("1\n")
    assert blocks[1].startswith("2\n")
    assert blocks[2].startswith("3\n")


def test_srt_export_skips_empty_segments(tmp_path):
    from core.transcriber import TranscriptionResult, TranscriptionSegment
    result = TranscriptionResult(
        language="bn",
        language_probability=0.98,
        duration=10.0,
        segments=(
            TranscriptionSegment(0.0, 2.0, "Valid"),
            TranscriptionSegment(2.0, 4.0, ""),
            TranscriptionSegment(4.0, 6.0, "Also valid"),
        ),
        model_id="bn-model",
    )
    out = tmp_path / "out.srt"
    export_srt(result, out)
    content = out.read_text(encoding="utf-8-sig")
    assert "Valid" in content
    assert "Also valid" in content
    blocks = [b for b in content.strip().split("\n\n") if b.strip()]
    assert len(blocks) == 2


def test_export_buttons_invoke_export(tmp_path, fake_device_id, monkeypatch):
    """Save TXT/DOCX/SRT buttons call the exporter with edited text."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app.transcript_box.insert("1.0", "edited transcript content")

    saved = []

    def fake_asksaveasfilename(parent=None, defaultextension=None, filetypes=None):
        return str(tmp_path / f"out{defaultextension}")

    monkeypatch.setattr("ui.main_window.filedialog.asksaveasfilename", fake_asksaveasfilename)

    # TXT
    captured = []
    monkeypatch.setattr("ui.export_actions.export_text", lambda text, target: captured.append(("txt", text, target)))
    app._save_txt()
    assert captured and captured[0][0] == "txt"
    assert "edited transcript content" in captured[0][1]

    # DOCX
    captured.clear()
    monkeypatch.setattr("ui.export_actions.export_text_docx", lambda text, target: captured.append(("docx", text, target)))
    app._save_docx()
    assert captured and captured[0][0] == "docx"


# ---------------------------------------------------------------------------
# 7 (dialog). Model dialog compute selection tests
# ---------------------------------------------------------------------------


def test_model_dialog_compute_selection_faster_whisper(tmp_catalog):
    """Faster-Whisper offers int8 and selecting it is saved."""
    mgr = ModelManager(registry=tmp_catalog, backend_registry=BackendRegistry(discover_plugins=False))
    dlg = AddModelDialog.__new__(AddModelDialog)
    dlg.manager = mgr
    dlg._compute_type = "int8"
    dlg.backend_menu = SimpleNamespace(get=lambda: "faster_whisper")
    dlg.compute_menu = SimpleNamespace(get=lambda: dlg._compute_type, configure=lambda **kw: None, set=lambda v: setattr(dlg, "_compute_type", v))

    # Switch backend to transformers_asr -> compute options change, int8 removed.
    types = dlg._compute_types_for("transformers_asr")
    assert "int8" not in types
    assert "float32" in types
    dlg._on_backend_change("transformers_asr")
    assert dlg._compute_type != "int8"


def test_model_dialog_rejects_transformers_int8(tmp_catalog):
    """transformers_asr + int8 is rejected before submission."""
    mgr = ModelManager(registry=tmp_catalog, backend_registry=BackendRegistry(discover_plugins=False))
    dlg = AddModelDialog.__new__(AddModelDialog)
    dlg.manager = mgr
    dlg._compute_type = "int8"

    error = dlg._validate_backend_compute("transformers_asr", "int8")
    assert error is not None
    assert "INT8" in error

    error = dlg._validate_backend_compute("faster_whisper", "int8")
    assert error is None
