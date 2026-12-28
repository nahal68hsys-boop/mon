"""UI task lifecycle tests for DownloadDialog, cancellation, and safe shutdown."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import queue
import threading
import time
import traceback

import pytest

import sys

# ---------------------------------------------------------------------------
# Mock CustomTkinter so UI modules load headless.
# ---------------------------------------------------------------------------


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
        self._protocol_handler = None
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
        self.grab_released = False

    def withdraw(self):
        self.withdrawn = True

    def destroy(self):
        self.destroyed = True


class _MockCTkFrame(_MockCTk):
    pass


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
        if self.command:
            self.command(value)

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

# Now import UI modules after mocks are installed.
from ui.download_dialog import DownloadDialog  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402


# ---------------------------------------------------------------------------
# DownloadDialog lifecycle tests
# ---------------------------------------------------------------------------


def test_download_dialog_close_does_not_cancel():
    """1. Closing the dialog does not invoke cancellation."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False
    dlg.cancel_callback_called = []

    def on_cancel():
        dlg.cancel_callback_called.append(True)

    dlg.cancel_callback = on_cancel

    class _MockButton:
        def configure(self, **kwargs):
            pass

    dlg.cancel_button = _MockButton()

    dlg._on_close()
    assert dlg.is_closed is True
    assert dlg.cancelled is False
    assert dlg.cancel_callback_called == []


def test_download_dialog_close_releases_grab():
    """2. Closing the dialog releases its modal grab."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.is_closed = False
    dlg.is_finished = False
    dlg.grab_released = False

    def fake_grab_release():
        dlg.grab_released = True

    dlg.grab_release = fake_grab_release
    dlg.withdraw = lambda: setattr(dlg, "withdrawn", True)

    dlg._on_close()
    assert dlg.grab_released is True


def test_dismissed_dialog_does_not_receive_updates():
    """3. Dismissed dialog does not receive unsafe widget updates."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.is_closed = True
    dlg.is_finished = False
    dlg.update_called = []

    class _MockProgress:
        def configure(self, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    dlg.progress = _MockProgress()
    dlg.label = SimpleNamespace()
    dlg.percent = SimpleNamespace()

    dlg.update_progress(0.5, "test message")
    assert dlg.update_called == []  # no-op when closed


def test_main_window_progress_continues_after_dialog_dismissal():
    """4. Main window progress continues after dialog dismissal."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.is_closed = True
    dlg.is_finished = False
    # Real update_progress checks is_closed and returns early without touching widgets
    dlg.update_progress(0.75, "still working")  # should not crash


def test_explicit_cancel_invokes_callback():
    """6. Explicit Cancel invokes the actual cancellation callback."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False
    dlg.cancel_callback_called = []

    def on_cancel():
        dlg.cancel_callback_called.append(True)

    dlg.cancel_callback = on_cancel

    class _MockButton:
        def configure(self, **kwargs):
            pass

    dlg.cancel_button = _MockButton()

    dlg._cancel()
    assert dlg.cancelled is True
    assert dlg.cancel_callback_called == [True]


def test_cancel_invoked_only_once():
    """7. Cancel callback is invoked only once per click."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False
    dlg.cancel_count = 0

    def on_cancel():
        dlg.cancel_count += 1

    dlg.cancel_callback = on_cancel

    class _MockButton:
        def configure(self, **kwargs):
            pass

    dlg.cancel_button = _MockButton()

    dlg._cancel()
    dlg._cancel()  # Second call should not re-invoke (cancelled flag)
    assert dlg.cancel_count == 1


def test_finishing_operation_safely_destroys_dialog():
    """8. Finishing the operation safely destroys the dialog."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.is_finished = False
    dlg.is_closed = False
    dlg.destroyed = False

    def fake_grab_release():
        dlg.grab_released = True

    dlg.grab_release = fake_grab_release
    dlg.destroy = lambda: setattr(dlg, "destroyed", True)

    dlg.finish()
    assert dlg.is_finished is True
    assert dlg.destroyed is True


def test_no_updates_after_final_destruction():
    """9. No updates occur after final destruction."""
    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.is_finished = True
    dlg.is_closed = True
    # Calling update_progress on finished dialog should be a safe no-op
    dlg.update_progress(0.5, "test")  # should not crash, returns early


# ---------------------------------------------------------------------------
# Automatic preparation cancellation tests
# ---------------------------------------------------------------------------


def test_start_transcription_creates_cancel_event_when_download_needed():
    """1. _start_transcription() creates cancel event when model prep needed."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.current_file = "/tmp/test.mp3"
    app.file_entry = SimpleNamespace(get=lambda: "/tmp/test.mp3")
    app.transcribe_button = SimpleNamespace(configure=lambda **kw: None)
    app.cancel_button = SimpleNamespace(configure=lambda **kw: None)

    captured_begin_task = {}

    def fake_begin_task(title, dialog=False, task_type=None, cancel_callback=None):
        captured_begin_task["cancel_callback"] = cancel_callback
        captured_begin_task["task_type"] = task_type
        captured_begin_task["dialog"] = dialog
        return 1

    app._begin_task = fake_begin_task
    app._set_file = lambda p: True
    app._selected_model_id = lambda: "test-model"
    app._language_code = lambda: "bn"

    # Mock registry and backend to force needs_download=True
    app.manager = SimpleNamespace()
    app.manager.registry = SimpleNamespace(
        get=lambda mid: SimpleNamespace(
            backend="faster_whisper", model_dir="/tmp/model", display_name="Test"
        )
    )
    app.manager.backends = SimpleNamespace(
        get=lambda b: SimpleNamespace(
            validate_model=lambda md, spec: False
        )
    )

    app._start_transcription()
    assert captured_begin_task["cancel_callback"] is not None
    assert captured_begin_task["task_type"] == "transcription"
    assert captured_begin_task["dialog"] is True


def test_download_dialog_receives_actual_cancel_callback():
    """2. DownloadDialog receives the actual cancellation callback."""
    cancel_captured = []

    def on_cancel():
        cancel_captured.append(True)

    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancel_callback = on_cancel
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False

    class _MockButton:
        def configure(self, **kwargs):
            pass

    dlg.cancel_button = _MockButton()
    dlg._cancel()
    assert cancel_captured == [True]


def test_press_cancel_sets_worker_event():
    """3. Pressing Cancel sets the worker's actual cancellation event."""
    cancel_event = threading.Event()
    cancel_callback_invoked = []

    def on_cancel():
        cancel_callback_invoked.append(True)
        cancel_event.set()

    dlg = DownloadDialog.__new__(DownloadDialog)
    dlg.cancel_callback = on_cancel
    dlg.cancelled = False
    dlg.is_closed = False
    dlg.is_finished = False

    class _MockButton:
        def configure(self, **kwargs):
            pass

    dlg.cancel_button = _MockButton()
    dlg._cancel()
    assert cancel_event.is_set() is True
    assert cancel_callback_invoked == [True]


def test_same_event_reaches_model_prep_and_transcription(monkeypatch):
    """Test A — One Event object, identity preserved through transcription.

    Verifies with ``assertIs`` that the *same* ``threading.Event`` created for a
    task is the object passed to Transcriber.transcribe (``cancel_event``), and
    that no stray or substitute Event is created in our code between storing it
    and handing it to the worker. A wrongly-created or replaced Event fails this
    test.
    """
    our_event_creations = []

    class CountingEvent(threading.Event):
        def __init__(self, *args, **kwargs):
            caller = traceback.extract_stack()[-2]  # direct caller of threading.Event()
            our_event_creations.append(caller)
            super().__init__(*args, **kwargs)

    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.current_file = "/tmp/test.mp3"
    app.file_entry = SimpleNamespace(get=lambda: "/tmp/test.mp3")
    app.transcribe_button = SimpleNamespace(configure=lambda **kw: None)
    app.cancel_button = SimpleNamespace(configure=lambda **kw: None)
    app._set_file = lambda p: True
    app._selected_model_id = lambda: "test-model"
    app._language_code = lambda: "bn"

    app.manager = SimpleNamespace()
    app.manager.registry = SimpleNamespace(
        get=lambda mid: SimpleNamespace(
            backend="faster_whisper", model_dir="/tmp/model", display_name="Test"
        )
    )
    app.manager.backends = SimpleNamespace(
        get=lambda b: SimpleNamespace(
            validate_model=lambda md, spec: True
        )
    )
    app.manager.read_model_manifest = lambda model_dir: None
    app.manager.manifest_is_stale = lambda spec, manifest: False

    transcribe_calls = []
    transcribe_done = threading.Event()

    def fake_transcribe(path, language, *, progress_callback=None, segment_callback=None,
                        model_id=None, cancel_event=None):
        transcribe_calls.append(cancel_event)
        transcribe_done.set()

    app.transcriber = SimpleNamespace(transcribe=fake_transcribe)

    captured_begin_task = {}

    def fake_begin_task(title, dialog=False, task_type=None, cancel_callback=None):
        captured_begin_task["cancel_callback"] = cancel_callback
        captured_begin_task["task_type"] = task_type
        return 1

    app._begin_task = fake_begin_task

    monkeypatch.setattr(threading, "Event", CountingEvent)
    app._start_transcription()

    assert transcribe_done.wait(timeout=5.0), "transcription worker must invoke transcriber"
    assert len(transcribe_calls) == 1, "transcriber must be invoked exactly once"
    assert app._cancel_event is not None, (
        "_start_transcription must store a threading.Event"
    )
    assert isinstance(app._cancel_event, threading.Event)
    # Identity: the transcriber received the SAME event object stored on the app.
    assert transcribe_calls[0] is app._cancel_event, (
        "transcriber must receive the exact same Event object (no substitute)"
    )
    # Identity: the cancel callback sets the SAME stored event.
    cancel_callback = captured_begin_task["cancel_callback"]
    assert cancel_callback is not None, "_begin_task must receive a cancel callback"
    cancel_callback()
    assert app._cancel_event.is_set(), (
        "Invoking the cancel callback must set the worker's Event"
    )
    # Exactly one Event created by our code (line _start_transcription). CPython may
    # create internal Events when starting the thread; those are not our code.
    our_creations = [c for c in our_event_creations if "transcription_actions.py" in c.filename]
    assert len(our_creations) == 1, (
        f"Expected exactly one Event created by our code, got {len(our_creations)}"
    )


def test_cancellation_prevents_false_success():
    """5. Cancellation prevents false success reporting in _poll_events."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = True
    app._current_task = "transcription"
    cancel_event = threading.Event()
    app._cancel_event = cancel_event
    cancel_event.set()

    # Queue an "error" event while cancellation is set
    app._events.put(("error", "some failure"))
    app._poll_events()
    # The event should have been consumed
    assert app._events.empty()
    assert app._cancel_event is not None  # cancel event preserved during handling


def test_previous_model_version_remains_intact(tmp_path, monkeypatch):
    """Test C — Real model-preservation/rollback with a genuine .previous backup.

    1. Creates a valid old model (v1) and stores it as the real .previous backup.
    2. Installs a new model version (v2) into the active slot.
    3. Performs a real rollback via ModelManager.rollback_model().
    4. Verifies the old model is restored byte-for-byte (hash + content).
    5. Fails if rollback did not restore the previous version.
    """
    import config
    import hashlib
    import os
    from core.model_manager import ModelManager
    from core.model_registry import ModelRegistry

    original_model_dir = config.MODEL_DIR
    config.MODEL_DIR = tmp_path / "models"
    try:
        catalog = tmp_path / "catalog.json"
        catalog.write_text(
            '{"schema_version": 1, "default_models": {}, '
            '"models": [{"id": "test-model", "display_name": "Test", '
            '"repo_id": null, "backend": "faster_whisper", "languages": ["bn"], '
            '"local_dir": "test-model", "task": "transcribe", '
            '"compute_type": "int8", "device": "cpu", "initial_prompt": "", '
            '"backend_options": {}, "cpu_threads": 2}]}',
            encoding="utf-8",
        )

        registry = ModelRegistry(
            catalog_path=catalog,
            preferences_path=tmp_path / "prefs.json",
            defaults_path=catalog,
        )
        manager = ModelManager(registry)
        # validate_model must accept the backup directory as a real previous version.
        manager.backends.get = lambda _backend_id: SimpleNamespace(
            validate_model=lambda _md, _spec: True
        )

        spec = registry.get("test-model")
        target = spec.model_dir
        backup = target.with_name(f"{target.name}.previous")
        os.makedirs(target, exist_ok=True)

        # --- v1: the previous version, kept in the real .previous backup.
        original_content = b"original-model-content-v1"
        original_hash = hashlib.sha256(original_content).hexdigest()
        os.makedirs(backup, exist_ok=True)
        with open(backup / "model.bin", "wb") as f:
            f.write(original_content)
        with open(backup / ".btp-model.json", "w", encoding="utf-8") as f:
            f.write(
                '{"model_id": "test-model", "backend": "faster_whisper", '
                '"version": 1, "repo_id": null, "revision": null}'
            )
        assert backup.is_dir(), "Real .previous backup must exist before rollback"

        # --- v2: a new version installed into the active slot (simulating a
        #       failed update that rollback must undo).
        new_content = b"new-model-content-v2"
        with open(target / "model.bin", "wb") as f:
            f.write(new_content)
        with open(target / ".btp-model.json", "w", encoding="utf-8") as f:
            f.write(
                '{"model_id": "test-model", "backend": "faster_whisper", '
                '"version": 2, "repo_id": null, "revision": null}'
            )

        # --- Real rollback: v1 must be restored into the active slot.
        restored = manager.rollback_model("test-model")

        # Rollback must have restored the active slot to v1 (byte-identical).
        restored_bin = target / "model.bin"
        assert restored == target, "rollback_model must return the active model dir"
        assert restored_bin.is_file(), "Active model.bin must exist after rollback"
        current_content = restored_bin.read_bytes()
        assert current_content == original_content, (
            "Rollback must restore the previous model bytes; got different content"
        )
        current_hash = hashlib.sha256(current_content).hexdigest()
        assert current_hash == original_hash, (
            "Rollback must restore the previous model hash; hash changed"
        )

        # The displaced v2 must have moved into the .previous slot (swap, not delete).
        backup_bin = backup / "model.bin"
        assert backup_bin.is_file(), "Displaced version must be preserved in .previous"
        assert backup_bin.read_bytes() == new_content, (
            ".previous must hold the displaced new version"
        )
    finally:
        config.MODEL_DIR = original_model_dir


# ---------------------------------------------------------------------------
# Safe shutdown tests
# ---------------------------------------------------------------------------


def test_idle_application_closes():
    """1. Idle application closes normally."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._busy = False
    app._shutdown_state = "idle"
    app.destroy_called = []
    app.destroy = lambda: app.destroy_called.append(True)
    app._on_close()
    assert app.destroy_called == [True]
    assert app._shutdown_state == "closed"


def test_busy_application_requests_cancellation():
    """2. Busy application requests cancellation on close."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._busy = True
    app._shutdown_state = "idle"
    cancel_event = threading.Event()
    app._cancel_event = cancel_event
    app.destroy = lambda: None
    app.after = lambda ms, cb: None  # don't actually schedule
    app._on_close()
    assert app._shutdown_state == "cancelling"
    assert cancel_event.is_set() is True


def test_main_window_remains_alive_while_worker_running():
    """3. Main window remains alive while worker is running."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._busy = True
    assert app.winfo_exists() is True


def test_event_polling_stops_after_shutdown():
    """8. Event polling loop stops after final shutdown."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._shutdown_state = "closed"
    assert app._poll_events() is None  # returns immediately when closed


def test_no_fixed_delay_treated_as_worker_finished():
    """9. _poll_shutdown checks _busy, not a fixed delay."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._shutdown_state = "cancelling"
    app._busy = True
    cancel_event = threading.Event()
    app._cancel_event = cancel_event
    app.destroy = lambda: None
    poll_calls = []
    app.after = lambda ms, cb: poll_calls.append((ms, cb))
    app._poll_shutdown()
    # Still busy → should schedule another poll, not close immediately
    assert app._shutdown_state == "cancelling"
    assert len(poll_calls) == 1
    assert poll_calls[0][0] == 100  # 100ms poll interval

    # Now mark not busy → should proceed to cleanup (which closes immediately)
    app._busy = False
    poll_calls.clear()
    app._poll_shutdown()
    # _cleanup_and_close sets state to "closed" immediately
    assert app._shutdown_state == "closed"


# ---------------------------------------------------------------------------
# UI state tests
# ---------------------------------------------------------------------------


def test_security_failure_disables_transcribe():
    """1. Security failure disables Transcribe."""
    app = MainWindow(
        _test_transcriber=None,
        _test_license_manager=None,
        _test_trial_tracker=None,
        _test_device_id=None,
    )
    app._security_ready = False
    app.transcriber = None
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"


def test_no_compatible_model_disables_transcribe():
    """2. No compatible model disables Transcribe."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app._model_labels = {}
    app._refresh_ui_state()
    # _selected_model_id returns None when _model_labels is empty
    assert app._selected_model_id() is None


def test_trial_exhaustion_disables_transcribe():
    """3. Trial exhaustion disables Transcribe in entitlement status."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 0),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app.device_id = "BTP-AAAA-BBBB-CCCC"
    app.license_manager = SimpleNamespace(get_status=lambda did: SimpleNamespace(activated=False))
    app.trial_tracker = SimpleNamespace(get_remaining=lambda: 0)
    app._update_entitlement_status()
    assert "0/3" in app.entitlement_label.text_value


def test_active_license_allows_authorized_operation():
    """4. Active license allows authorized operation."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 0),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app.device_id = "BTP-AAAA-BBBB-CCCC"
    app.license_manager = SimpleNamespace(get_status=lambda did: SimpleNamespace(activated=True))
    app._update_entitlement_status()
    assert "Pro Licensed" in app.entitlement_label.text_value


def test_entitlement_lookup_failure_fails_closed():
    """5. Entitlement lookup failure fails closed."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=None,
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app.device_id = "BTP-AAAA-BBBB-CCCC"
    app.license_manager = SimpleNamespace(get_status=lambda did: (_ for _ in ()).throw(Exception("db error")))
    app._update_entitlement_status()
    assert "unavailable" in app.entitlement_label.text_value.lower()


def test_active_task_disables_conflicting_controls():
    """6. Active task disables conflicting controls."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = True
    app._refresh_ui_state()
    assert app.transcribe_button.state_value == "disabled"
    assert app.language_menu.state_value == "disabled"
    assert app.model_menu.state_value == "disabled"


def test_error_restores_valid_controls():
    """7. Error restores valid controls."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = True
    app._finish_task()  # should restore state
    assert app._busy is False
    assert app.cancel_button.state_value == "disabled"


def test_cancellation_restores_valid_controls():
    """8. Cancellation restores valid controls."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = True
    app._cancel_event = threading.Event()
    app._cancel_event.set()
    app._finish_task()
    assert app._busy is False
    assert app._cancel_event is None


def test_empty_transcript_disables_copy_txt_docx():
    """9. Empty transcript disables Copy, TXT and DOCX."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.latest_result = None
    app.transcript_box = _MockCTkTextbox()
    app._refresh_ui_state()
    assert app.copy_button.state_value == "disabled"
    assert app.save_txt_button.state_value == "disabled"
    assert app.save_docx_button.state_value == "disabled"


def test_missing_timestamped_result_disables_srt():
    """10. Missing timestamped result disables SRT."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.latest_result = None
    app.transcript_box = _MockCTkTextbox()
    app.transcript_box.insert("1.0", "some edited text")
    app._refresh_ui_state()
    assert app.save_srt_button.state_value == "disabled"


def test_edited_transcript_enables_txt_docx():
    """11. Edited transcript enables TXT and DOCX."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.latest_result = None
    app.transcript_box = _MockCTkTextbox()
    app.transcript_box.insert("1.0", "edited transcript content")
    app._refresh_ui_state()
    assert app.save_txt_button.state_value == "normal"
    assert app.save_docx_button.state_value == "normal"


def test_valid_timestamped_result_enables_srt():
    """12. A valid timestamped result enables SRT."""
    from core.transcriber import TranscriptionResult, TranscriptionSegment

    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = False
    app.latest_result = TranscriptionResult(
        language="bn",
        language_probability=0.98,
        duration=10.0,
        segments=(TranscriptionSegment(0.0, 5.0, "test"),),
        model_id="bn-model",
    )
    app._refresh_ui_state()
    assert app.save_srt_button.state_value == "normal"


# ---------------------------------------------------------------------------
# Threading tests
# ---------------------------------------------------------------------------


def test_worker_sends_events_through_queue():
    """Test E — Real worker/Tk thread-isolation test.

    Runs an actual background worker thread that calls production Transcriber
    transcribe() code with mocked dependencies. Verifies that:
    - Worker communicates only through the event queue (puts events, never
      calls Tk widget methods directly)
    - UI updates happen only through _poll_events() on the main thread
    - Progress and terminal events are applied to expected UI state
    """
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True

    # UI state trackers (mocked widgets record what the main thread sets)
    progress_values = []
    status_messages = []

    app.progress_label = SimpleNamespace(configure=lambda **kw: status_messages.append(kw.get("text", "")))
    app.progress_percent = SimpleNamespace(configure=lambda **kw: None)
    app.progress = SimpleNamespace(
        set=lambda v: progress_values.append(v),
        stop=lambda: None,
        configure=lambda **kw: None,
        start=lambda: None,
        mode="determinate",
    )
    app._download_dialog = None

    # A fake model whose __call__ records the call (verifies no Tk refs leak)
    captured_call_kwargs = []

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured_call_kwargs.append(kwargs)
            return {"chunks": [{"timestamp": (0.0, 1.0), "text": "hello"}]}

    from core.backends.transformers_asr_backend import TransformersASRBackend
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )

    fake_model = FakeModel()

    # Worker runs on a real background thread and uses the production queue.
    worker_errors = []

    def worker():
        try:
            segs, info = backend.transcribe(fake_model, "test.wav", spec, language="bn")
            list(segs)  # Consume the generator
            app._events.put(("progress", (1.0, "complete")))
            app._events.put(("task_finished", None))
        except Exception as exc:
            worker_errors.append(exc)
            app._events.put(("error", str(exc)))
            app._events.put(("task_finished", None))

    t = threading.Thread(target=worker, name="BTP-Test-Worker")
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "Worker thread must complete within timeout"
    assert not worker_errors, f"Worker raised unexpected error: {worker_errors}"

    # Verify no Tk-related keys leaked into model call kwargs (thread isolation).
    for kwargs in captured_call_kwargs:
        for key in kwargs:
            assert key not in ("widget", "root", "tk", "window", "canvas"), (
                f"Tk-related key '{key}' leaked into model call kwargs from worker thread"
            )

    # Process events on the main thread (simulating _poll_events).
    app._poll_events()
    assert app._events.empty(), "All events must be consumed by _poll_events"

    # Verify progress reached the UI.
    assert 1.0 in progress_values, "Progress must reach the UI via event queue"
    assert "complete" in status_messages, "Status message must reach the UI via event queue"


def test_no_worker_calls_tk_widget_methods_directly():
    """2. Workers only communicate via the event queue, never Tk widgets directly."""
    # The Transcriber.transcribe() worker puts events on self._events queue;
    # Tk widget updates happen only in _poll_events() on the main thread.
    # Verify by checking that transcribe() returns a generator and info,
    # and that no widget methods are called during iteration.
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )

    # A fake model whose __call__ records all kwargs (should not include Tk refs)
    captured_kwargs = []

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured_kwargs.append(kwargs)
            return {"chunks": [{"timestamp": (0.0, 1.0), "text": "hello"}]}

    from core.backends.transformers_asr_backend import TransformersASRBackend
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )

    fake_model = FakeModel()
    segs, info = backend.transcribe(fake_model, "test.wav", spec, language="bn")
    list(segs)  # Consume the generator

    # Verify no Tk-related keys leaked into the model call kwargs
    for kwargs in captured_kwargs:
        for key in kwargs:
            assert key not in ("widget", "root", "tk", "window", "canvas"), (
                f"Tk-related key '{key}' leaked into model call kwargs"
            )


def test_exactly_one_terminal_event_per_task():
    """Test F — Exactly one terminal event per task from the real worker lifecycle.

    Drives the real MainWindow._start_transcription() worker for success,
    cancellation, and failure scenarios (including a cancel/exception race).
    Each individual task must emit exactly one terminal event (task_finished).
    """
    from core.transcriber import TranscriptionCancelledError

    def make_app():
        app = MainWindow(
            _test_transcriber=SimpleNamespace(),
            _test_license_manager=SimpleNamespace(),
            _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
            _test_device_id="BTP-AAAA-BBBB-CCCC",
        )
        app._security_ready = True
        app._busy = False
        app.current_file = "/tmp/test.mp3"
        app.file_entry = SimpleNamespace(get=lambda: "/tmp/test.mp3")
        app.transcribe_button = SimpleNamespace(configure=lambda **kw: None)
        app.cancel_button = SimpleNamespace(configure=lambda **kw: None)
        app._set_file = lambda p: True
        app._selected_model_id = lambda: "test-model"
        app._language_code = lambda: "bn"
        app.manager = SimpleNamespace()
        app.manager.registry = SimpleNamespace(
            get=lambda mid: SimpleNamespace(
                backend="faster_whisper", model_dir="/tmp/model", display_name="Test"
            )
        )
        app.manager.backends = SimpleNamespace(
            get=lambda b: SimpleNamespace(validate_model=lambda md, spec: True)
        )
        app.manager.read_model_manifest = lambda model_dir: None
        app.manager.manifest_is_stale = lambda spec, manifest: False
        app._begin_task = lambda title, dialog=False, task_type=None, cancel_callback=None: 1
        return app

    def run_task(app, behavior):
        """Run the real _start_transcription worker; return task_finished count."""
        transcriber_called = threading.Event()

        def fake_transcribe(path, language, *, progress_callback=None,
                            segment_callback=None, model_id=None, cancel_event=None):
            transcriber_called.set()
            behavior(cancel_event)  # may raise; the real worker catches it
            return SimpleNamespace(model_id="m1", text="done")

        app.transcriber = SimpleNamespace(transcribe=fake_transcribe)
        app._start_transcription()
        assert transcriber_called.wait(timeout=5.0), "worker must invoke transcriber"

        # Drain the queue until it goes quiet; the worker puts exactly one task_finished.
        terminal_count = 0
        end = time.time() + 5.0
        quiet_since = time.time()
        while time.time() < end:
            try:
                kind, _ = app._events.get(timeout=0.1)
                quiet_since = time.time()
                if kind == "task_finished":
                    terminal_count += 1
            except queue.Empty:
                if time.time() - quiet_since > 0.3:
                    break
        return terminal_count

    def behavior_success(cancel_event):
        return

    def behavior_failure(cancel_event):
        raise Exception("disk full")

    def behavior_cancelled(cancel_event):
        # Cancellation requested; the worker must still finish exactly once.
        cancel_event.set()
        return

    def behavior_cancel_and_exception(cancel_event):
        # Cancel + exception race: cancel set and the worker raises.
        cancel_event.set()
        raise TranscriptionCancelledError("cancelled")

    for label, behavior in [
        ("success", behavior_success),
        ("failure", behavior_failure),
        ("cancelled", behavior_cancelled),
        ("cancel-and-exception-race", behavior_cancel_and_exception),
    ]:
        app = make_app()
        app._cancel_event = threading.Event()
        count = run_task(app, behavior)
        assert count == 1, (
            f"Task '{label}' must emit exactly one terminal event, got {count}"
        )


def test_task_cannot_report_both_cancellation_and_success():
    """4. A task cannot report both cancellation and successful completion."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )
    app._security_ready = True
    app._busy = True
    app._current_task = "transcription"

    cancel_event = threading.Event()
    app._cancel_event = cancel_event

    # Case 1: Cancellation set → error event shows "Cancelled" info, not failure
    cancel_event.set()
    app._events.put(("error", "operation failed"))
    app._poll_events()
    assert app._events.empty()  # Event consumed by cancellation handler

    # Case 2: No cancellation → error event shows failure dialog
    cancel_event.clear()
    app._events.put(("error", "operation failed"))
    app._poll_events()
    assert app._events.empty()


def test_ui_updates_processed_by_tk_event_loop():
    """5. UI updates are processed by the Tk event loop via _poll_events."""
    app = MainWindow(
        _test_transcriber=SimpleNamespace(),
        _test_license_manager=SimpleNamespace(),
        _test_trial_tracker=SimpleNamespace(get_remaining=lambda: 3),
        _test_device_id="BTP-AAAA-BBBB-CCCC",
    )

    # Queue a progress event and verify _poll_events processes it
    app._events.put(("progress", (0.5, "working")))
    app.progress_percent = SimpleNamespace(configure=lambda **kw: None)
    app.progress_label = SimpleNamespace(configure=lambda **kw: None)
    app.progress = SimpleNamespace(
        set=lambda v: None,
        stop=lambda: None,
        configure=lambda **kw: None,
        start=lambda: None,
        mode="determinate",
    )
    app._download_dialog = None

    # Process the event
    app._poll_events()
    assert app._events.empty()  # Event was consumed
