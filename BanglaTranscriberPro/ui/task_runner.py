"""TaskRunnerMixin: part of MainWindow."""
from __future__ import annotations

import queue
from tkinter import filedialog, messagebox
from ui.download_dialog import DownloadDialog


class TaskRunnerMixin:
    def _queue_progress(self, fraction: float | None, message: str) -> None:
        self._events.put(("progress", (fraction, message)))

    def _begin_task(self, title: str, dialog: bool = False, task_type: str | None = None, cancel_callback=None) -> None:
        self._task_sequence += 1
        task_seq = self._task_sequence
        self._busy = True
        self.progress.set(0)
        self.progress_label.configure(text=title)
        self.progress_percent.configure(text="0%")
        self._current_task = task_type
        for control in self._task_controls:
            control.configure(state="disabled")
        if dialog:
            try:
                self._download_dialog = DownloadDialog(self, title, cancel_callback=cancel_callback)
            except Exception:
                self._download_dialog = None
        return task_seq

    def _poll_events(self) -> None:
        if self._shutdown_state == "closed":
            return
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "progress":
                    fraction, message = payload
                    self.progress_label.configure(text=message)
                    if fraction is None:
                        self.progress.configure(mode="indeterminate")
                        self.progress.start()
                        self.progress_percent.configure(text="Working…")
                    else:
                        self.progress.stop()
                        self.progress.configure(mode="determinate")
                        value = max(0.0, min(1.0, float(fraction)))
                        self.progress.set(value)
                        self.progress_percent.configure(text=f"{round(value * 100)}%")
                    if self._download_dialog:
                        self._download_dialog.update_progress(fraction, message)
                elif kind == "segment":
                    current = self.transcript_box.get("1.0", "end-1c")
                    if current.startswith("Your transcript will appear here"):
                        self.transcript_box.delete("1.0", "end")
                        current = ""
                    self.transcript_box.insert("end", ("\n" if current else "") + str(payload))
                    self.transcript_box.see("end")
                elif kind == "transcription_done":
                    self.latest_result = payload
                    self.transcript_box.delete("1.0", "end")
                    self.transcript_box.insert("1.0", payload.text)
                    self._set_status(f"Completed with model: {payload.model_id or 'unknown'}")
                    self._update_entitlement_status()
                elif kind == "success":
                    self._set_status(str(payload))
                    messagebox.showinfo("Task complete", str(payload), parent=self)
                    self._refresh_models()
                elif kind == "error":
                    self._set_status("Task failed")
                    cancel_event = self._cancel_event
                    if cancel_event is not None and cancel_event.is_set():
                        task = self._current_task or "operation"
                        messagebox.showinfo("Cancelled", f"{task} was cancelled.", parent=self)
                        self._set_status(f"{task} cancelled")
                    else:
                        messagebox.showerror("Operation failed", str(payload), parent=self)
                elif kind == "task_finished":
                    # Only the most recent task's completion is honored; an
                    # older task's terminal event cannot overwrite newer state.
                    self._finish_task()
        except queue.Empty:
            pass
        if self.winfo_exists() and self._shutdown_state != "closed":
            self.after(120, self._poll_events)

    def _finish_task(self) -> None:
        if not self._busy:
            return
        self._busy = False
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self._cancel_event = None
        self.cancel_button.configure(state="disabled")
        if self._download_dialog:
            self._download_dialog.finish()
            self._download_dialog = None
        self._refresh_ui_state()
        self._update_entitlement_status()
