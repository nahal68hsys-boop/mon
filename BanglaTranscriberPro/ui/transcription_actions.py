"""TranscriptionMixin: part of MainWindow."""
from __future__ import annotations

import threading
from tkinter import filedialog, messagebox


class TranscriptionMixin:
    def _start_transcription(self) -> None:
        if self._busy:
            return
        path = self.file_entry.get().strip() or self.current_file or ""
        if not path:
            messagebox.showwarning("Choose a file", "Select an audio or video file first.", parent=self)
            return
        if not self._set_file(path):
            return
        if not self._security_ready or not self.transcriber:
            messagebox.showerror("Security initialization failed", self.security_error or "Could not initialize licensing/trial services. Transcription is disabled.", parent=self)
            return
        language = self._language_code()
        model_id = self._selected_model_id()
        if not model_id:
            messagebox.showwarning("No model available", "Add a model compatible with the selected language.", parent=self)
            return
        self.latest_result = None
        try:
            spec = self.manager.registry.get(model_id)
            backend = self.manager.backends.get(spec.backend)
            model_valid = backend.validate_model(spec.model_dir, spec)
            manifest = self.manager.read_model_manifest(spec.model_dir) if model_valid else None
            manifest_stale = self.manager.manifest_is_stale(spec, manifest) if manifest else False
            needs_download = (not model_valid) or manifest_stale
        except Exception:
            needs_download = True

        cancel_event = threading.Event()
        self._cancel_event = cancel_event

        def on_cancel() -> None:
            cancel_event.set()

        self._begin_task(
            "Starting transcription",
            dialog=needs_download,
            task_type="transcription",
            cancel_callback=on_cancel,
        )
        self.transcribe_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")

        def progress(fraction: float | None, message: str) -> None:
            self._queue_progress(fraction, message)

        def segment_callback(segment) -> None:
            self._events.put(("segment", segment.text))

        def work() -> None:
            try:
                result = self.transcriber.transcribe(
                    path, language, progress_callback=progress,
                    segment_callback=segment_callback, model_id=model_id,
                    cancel_event=cancel_event,
                )
                self._events.put(("transcription_done", result))
            except Exception as exc:
                self._events.put(("error", str(exc)))
            finally:
                self._events.put(("task_finished", None))

        threading.Thread(target=work, name="BTP-Transcription", daemon=True).start()

    def _cancel_transcription(self) -> None:
        cancel_event = self._cancel_event
        if cancel_event is not None:
            cancel_event.set()
        self.cancel_button.configure(state="disabled")
        self._set_status("Cancellation requested…")
