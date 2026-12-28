"""Responsive CustomTkinter desktop UI for BanglaTranscriber Pro."""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover - core-only test environment
    ctk = None

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # optional drag-and-drop support
    DND_FILES = None
    TkinterDnD = None

from core.exporter import export_srt, export_text, export_text_docx
from core.model_manager import ModelManager, get_default_model_manager
from core.transcriber import Transcriber, TranscriptionResult, TranscriptionCancelledError
from security.hwid import get_device_id
from security.license_manager import LicenseManager
from security.trial_tracker import TrialStore
from ui.activation_dialog import ActivationDialog
from ui.download_dialog import DownloadDialog
from ui.model_dialog import AddModelDialog
from ui.layout import LayoutMixin
from ui.model_actions import ModelActionsMixin
from ui.transcription_actions import TranscriptionMixin
from ui.task_runner import TaskRunnerMixin
from ui.export_actions import ExportMixin
from ui.ui_helpers import SUPPORTED_FILETYPES, parse_drop_data, model_display_map



if ctk is not None:
    class _BaseWindow(ctk.CTk):
        def __init__(self) -> None:
            super().__init__()
            self.drag_drop_enabled = False
            if TkinterDnD is not None:
                try:
                    # Official TkinterDnD2 integration for an existing
                    # CustomTkinter root (rather than creating a second Tk root).
                    TkinterDnD.require(self)
                    self.drag_drop_enabled = True
                except Exception:
                    self.drag_drop_enabled = False

    class MainWindow(
        LayoutMixin, ModelActionsMixin, TranscriptionMixin, TaskRunnerMixin, ExportMixin,
        _BaseWindow,
    ):
        def __init__(
            self,
            model_manager: ModelManager | None = None,
            *,
            # Test-only dependency injection. When provided, security
            # initialization is skipped entirely and the injected objects are
            # used as-is. This keeps Linux/headless testing possible without
            # silently bypassing security in production customer mode.
            _test_transcriber: Transcriber | None = None,
            _test_license_manager: LicenseManager | None = None,
            _test_trial_tracker: TrialStore | None = None,
            _test_device_id: str | None = None,
        ) -> None:
            super().__init__()
            self.title("BanglaTranscriber Pro")
            self.geometry("1080x760")
            self.minsize(900, 650)
            ctk.set_appearance_mode("System")
            ctk.set_default_color_theme("blue")

            self.manager = model_manager or get_default_model_manager()
            self.device_id: str | None = None
            self.trial_tracker: TrialStore | None = None
            self.transcriber: Transcriber | None = None
            self.license_manager: LicenseManager | None = None
            self.latest_result: TranscriptionResult | None = None
            self.current_file: str | None = None
            self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
            self._busy = False
            self._cancel_event: threading.Event | None = None
            self._model_labels: dict[str, str] = {}
            self._language_by_label = {"বাংলা": "bn", "English": "en"}
            self._language_label_by_code = {"bn": "বাংলা", "en": "English"}
            self._download_dialog: DownloadDialog | None = None
            self._security_ready = False
            self.security_error = ""
            self._current_task: str | None = None
            self._task_sequence: int = 0
            self._shutdown_state: str = "idle"  # idle | cancelling | waiting | cleaning | closed

            # Test-only injection takes precedence: never fall back to
            # production security initialization when injected objects are given.
            if _test_transcriber is not None or _test_license_manager is not None or _test_trial_tracker is not None or _test_device_id is not None:
                self.device_id = _test_device_id
                self.license_manager = _test_license_manager or LicenseManager()
                self.trial_tracker = _test_trial_tracker
                self.transcriber = _test_transcriber
                self._security_ready = True
                self.security_error = ""
            else:
                self._initialize_security_services()

            self._build_layout()
            if not self._security_ready:
                self.transcribe_button.configure(state="disabled")
            self._refresh_models()
            self._update_entitlement_status()
            self._refresh_ui_state()
            self._install_drag_drop()
            self.after(120, self._poll_events)
            self.protocol("WM_DELETE_WINDOW", self._on_close)

        def _initialize_security_services(self) -> None:
            try:
                self.device_id = get_device_id()
                self.license_manager = LicenseManager()
                self.trial_tracker = TrialStore(device_id=self.device_id)
                self.transcriber = Transcriber(
                    model_manager=self.manager,
                    license_manager=self.license_manager,
                    trial_tracker=self.trial_tracker,
                    enforce_access=True,
                )
            except Exception as exc:
                # FAIL-CLOSED: Never bypass licensing or trial enforcement when
                # hardware identity fails. Disable transcription and show a
                # clear error instead of falling back to enforce_access=False.
                self.security_error = str(exc)
                self.transcriber = None
                self.trial_tracker = None
                self.license_manager = None
                self._security_ready = False
            else:
                self.security_error = ""
                self._security_ready = True


        def _set_status(self, message: str) -> None:
            self.progress_label.configure(text=message)

        def _update_entitlement_status(self) -> None:
            if not self._security_ready or not self.device_id or not self.license_manager:
                self.entitlement_label.configure(text="Security services unavailable", fg_color=("#fce7d5", "#57351e"))
                self.activate_button.configure(text="Activate License", state="disabled")
                return
            try:
                status = self.license_manager.get_status(self.device_id)
                if status.activated:
                    self.entitlement_label.configure(text="Pro Licensed · Lifetime", fg_color=("#d8f5e4", "#173d2a"))
                    self.activate_button.configure(text="License Active", state="disabled")
                else:
                    remaining = self.trial_tracker.get_remaining() if self.trial_tracker else 0
                    self.entitlement_label.configure(text=f"Free Trial: {remaining}/3 files left", fg_color=("#e8eef8", "#243348"))
                    self.activate_button.configure(text="Activate License", state="normal")
            except Exception as exc:
                self.entitlement_label.configure(text=f"Trial unavailable: {exc}", fg_color=("#fce7d5", "#57351e"))

        def _refresh_ui_state(self) -> None:
            """Centralized control state based on security, task, model, and entitlement."""
            security_ok = self._security_ready and self.transcriber is not None
            not_busy = not self._busy
            model_id = self._selected_model_id()
            file_available = bool(self.current_file or self.file_entry.get().strip())
            has_transcript = bool(self._edited_text())

            # Entitlement check: activated license OR remaining trial.
            # Fail closed on any lookup error.
            entitlement_ok = False
            if security_ok and self.license_manager:
                try:
                    status = self.license_manager.get_status(self.device_id)
                    if status.activated:
                        entitlement_ok = True
                    else:
                        remaining = self.trial_tracker.get_remaining() if self.trial_tracker else 0
                        entitlement_ok = remaining > 0
                except Exception:
                    # Fail closed: do not enable transcription on lookup error.
                    entitlement_ok = False

            can_transcribe = security_ok and not_busy and model_id is not None and file_available and entitlement_ok

            # Transcribe: only when security is OK, no task active, model selected, file available.
            self.transcribe_button.configure(state="normal" if can_transcribe else "disabled")
            # Cancel: only meaningful during an active task.
            self.cancel_button.configure(state="normal" if self._busy else "disabled")

            # Model/language controls: disabled during active tasks.
            model_state = "normal" if not_busy else "disabled"
            self.language_menu.configure(state=model_state)
            self.model_menu.configure(state=model_state)
            self.manage_models_button.configure(state=model_state)
            self.prepare_model_button.configure(state=model_state)
            self.update_model_button.configure(state=model_state)
            self.reload_models_button.configure(state=model_state)
            self.rollback_button.configure(state=model_state)

            # Activate: only when security ready and not yet activated.
            if security_ok and self.license_manager:
                try:
                    status = self.license_manager.get_status(self.device_id)
                    self.activate_button.configure(state="disabled" if status.activated else "normal")
                except Exception:
                    self.activate_button.configure(state="normal")
            else:
                self.activate_button.configure(state="disabled")

            # Export buttons: only when there is content to export.
            export_state = "normal" if has_transcript else "disabled"
            self.copy_button.configure(state=export_state)
            # Save TXT/DOCX use edited text; Save SRT needs a valid timestamped result.
            save_text_state = "normal" if has_transcript else "disabled"
            self.save_txt_button.configure(state=save_text_state)
            self.save_docx_button.configure(state=save_text_state)
            save_srt_state = "normal" if self.latest_result is not None else "disabled"
            self.save_srt_button.configure(state=save_srt_state)

        def _on_close(self) -> None:
            """Handle application shutdown safely while background operations may be active.

            State machine: idle -> cancelling -> waiting -> cleaning -> closed.
            Never destroys widgets while workers may still communicate with them.
            """
            if self._shutdown_state == "closed":
                return
            if not self._busy:
                self._shutdown_state = "closed"
                self.destroy()
                return
            # Busy: request cancellation and wait asynchronously for the worker.
            self._shutdown_state = "cancelling"
            cancel_event = self._cancel_event
            if cancel_event is not None:
                cancel_event.set()
            self.after(100, self._poll_shutdown)

        def _poll_shutdown(self) -> None:
            """Asynchronously wait for background worker to finish during shutdown."""
            if self._shutdown_state == "closed":
                return
            if self._shutdown_state == "cancelling":
                if not self._busy:
                    self._shutdown_state = "cleaning"
                    self._cleanup_and_close()
                else:
                    # Still waiting; poll again without blocking the UI thread.
                    self.after(100, self._poll_shutdown)
            elif self._shutdown_state == "cleaning":
                self._cleanup_and_close()

        def _cleanup_and_close(self) -> None:
            """Release resources and close the window once workers have exited."""
            try:
                if self._download_dialog:
                    self._download_dialog.finish()
                    self._download_dialog = None
            except Exception:
                pass
            self._shutdown_state = "closed"
            self.destroy()

        def _open_activation(self) -> None:
            if not self.device_id:
                messagebox.showerror("Device ID unavailable", self.security_error or "Activation is supported on Windows only.", parent=self)
                return
            ActivationDialog(self, self.device_id, self.license_manager, self._on_license_activated)

        def _on_license_activated(self) -> None:
            """Refresh entitlement UI after a successful license activation.

            Re-reads the actual license status from the license manager,
            updates the entitlement label, and refreshes all UI control
            states so the Transcribe button becomes enabled immediately
            when an activated license grants entitlement.
            """
            if not self._security_ready or not self.license_manager:
                return
            try:
                status = self.license_manager.get_status(self.device_id)
                if not status.activated:
                    # Activation was not actually successful; do not enable
                    # Transcribe merely because the dialog was shown.
                    self._update_entitlement_status()
                    return
                self._update_entitlement_status()
                self._refresh_ui_state()
            except Exception:
                # Fail closed: do not enable Transcribe if entitlement
                # verification cannot be confirmed. Still refresh control
                # state so a stale Transcribe button is never left enabled.
                self._update_entitlement_status()
                self._refresh_ui_state()


else:
    class MainWindow:  # pragma: no cover - dependency guard
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("CustomTkinter is not installed. Run: pip install -r requirements.txt")
