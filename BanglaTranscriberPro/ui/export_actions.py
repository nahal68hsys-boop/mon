"""ExportMixin: part of MainWindow."""
from __future__ import annotations

from tkinter import filedialog, messagebox
from core.exporter import export_srt, export_text, export_text_docx


class ExportMixin:
    def _copy_text(self) -> None:
        text = self.transcript_box.get("1.0", "end-1c")
        if not text.strip():
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Transcript copied to clipboard")

    def _edited_text(self) -> str:
        return self.transcript_box.get("1.0", "end-1c").strip()

    def _save_txt(self) -> None:
        text = self._edited_text()
        if not text:
            messagebox.showwarning("No transcript", "There is no transcript to save.", parent=self)
            return
        target = filedialog.asksaveasfilename(parent=self, defaultextension=".txt", filetypes=[("Text file", "*.txt")])
        if not target:
            return
        try:
            export_text(text, target)
            self._set_status(f"Saved TXT: {target}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)

    def _save_docx(self) -> None:
        text = self._edited_text()
        if not text:
            messagebox.showwarning("No transcript", "There is no transcript to save.", parent=self)
            return
        target = filedialog.asksaveasfilename(parent=self, defaultextension=".docx", filetypes=[("Word document", "*.docx")])
        if not target:
            return
        try:
            export_text_docx(text, target)
            self._set_status(f"Saved DOCX: {target}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)

    def _save_srt(self) -> None:
        if self.latest_result is None:
            messagebox.showwarning("No timed transcript", "Run a transcription before saving SRT.", parent=self)
            return
        target = filedialog.asksaveasfilename(parent=self, defaultextension=".srt", filetypes=[("SubRip subtitles", "*.srt")])
        if not target:
            return
        try:
            export_srt(self.latest_result, target)
            self._set_status(f"Saved SRT: {target}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)
