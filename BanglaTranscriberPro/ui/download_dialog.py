"""Non-blocking model download progress window with cancellation."""
from __future__ import annotations

from typing import Callable, Optional

try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover - core-only test environment
    ctk = None


if ctk is not None:
    class DownloadDialog(ctk.CTkToplevel):
        def __init__(
            self,
            master,
            model_name: str,
            *,
            cancel_callback: Optional[Callable[[], None]] = None,
        ) -> None:
            super().__init__(master)
            self.title("Preparing AI Model")
            self.geometry("520x210")
            self.resizable(False, False)
            self.transient(master)
            self.protocol("WM_DELETE_WINDOW", self._on_close)
            self.model_name = model_name
            self.cancel_callback = cancel_callback
            self.cancelled = False
            self.is_closed = False
            self.is_finished = False

            self.label = ctk.CTkLabel(self, text=f"Preparing {model_name}", wraplength=460, justify="left")
            self.label.pack(fill="x", padx=20, pady=(20, 12))
            self.progress = ctk.CTkProgressBar(self, mode="determinate")
            self.progress.pack(fill="x", padx=20, pady=5)
            self.progress.set(0)
            self.percent = ctk.CTkLabel(self, text="0%")
            self.percent.pack(anchor="e", padx=20, pady=(2, 10))

            btn_row = ctk.CTkFrame(self, fg_color="transparent")
            btn_row.pack(fill="x", padx=20, pady=(0, 20))
            self.cancel_button = ctk.CTkButton(btn_row, text="Cancel", width=100, command=self._cancel, fg_color="transparent", border_width=1)
            self.cancel_button.pack(side="right")

            self.deiconify()
            self.grab_set()

        def _cancel(self) -> None:
            if self.is_finished or self.is_closed or self.cancelled:
                return
            self.cancelled = True
            if self.cancel_callback:
                try:
                    self.cancel_callback()
                except Exception:
                    pass
            self.cancel_button.configure(state="disabled", text="Cancelling…")

        def _on_close(self) -> None:
            # Closing the dialog does NOT cancel the download. Dismiss the
            # window but keep the dialog object valid so progress updates can
            # still arrive. The dialog is only destroyed by finish() after the
            # background task completes.
            self.is_closed = True
            try:
                self.grab_release()
            except Exception:
                pass
            self.withdraw()

        def update_progress(self, fraction: float | None, message: str) -> None:
            if self.is_finished or self.is_closed:
                return
            self.label.configure(text=message)
            if fraction is None:
                self.progress.configure(mode="indeterminate")
                self.progress.start()
                self.percent.configure(text="Working…")
            else:
                self.progress.stop()
                self.progress.configure(mode="determinate")
                value = max(0.0, min(1.0, float(fraction)))
                self.progress.set(value)
                self.percent.configure(text=f"{round(value * 100)}%")

        def finish(self) -> None:
            if self.is_finished:
                return
            self.is_finished = True
            self.is_closed = True
            try:
                self.grab_release()
            except Exception:
                pass
            self.destroy()
else:
    class DownloadDialog:  # pragma: no cover - dependency guard
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("CustomTkinter is not installed. Run: pip install -r requirements.txt")
