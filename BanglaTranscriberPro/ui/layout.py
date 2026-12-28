"""LayoutMixin: part of MainWindow."""
from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover - core-only test environment
    ctk = None
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # optional drag-and-drop support
    DND_FILES = None
    TkinterDnD = None
from ui.ui_helpers import parse_drop_data
from ui.ui_helpers import SUPPORTED_FILETYPES


class LayoutMixin:
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        header = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 10))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="BanglaTranscriber Pro", font=ctk.CTkFont(size=28, weight="bold")).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(header, text="Offline AI transcription · CPU optimized", text_color=("#5b6472", "#aab2bf")).grid(row=1, column=0, sticky="w", pady=(2, 0))
        status_frame = ctk.CTkFrame(header, fg_color="transparent")
        status_frame.grid(row=0, column=1, rowspan=2, sticky="e")
        self.entitlement_label = ctk.CTkLabel(status_frame, text="Checking license…", corner_radius=8, width=190, height=34, fg_color=("#e8eef8", "#243348"))
        self.entitlement_label.pack(side="left", padx=(0, 10))
        self.activate_button = ctk.CTkButton(status_frame, text="Activate License", width=135, command=self._open_activation)
        self.activate_button.pack(side="left")

        controls = ctk.CTkFrame(self, corner_radius=14)
        controls.grid(row=1, column=0, sticky="ew", padx=24, pady=10)
        controls.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(controls, text="Media file", font=ctk.CTkFont(weight="bold")).grid(row=0, column=0, padx=(16, 8), pady=16, sticky="w")
        self.file_entry = ctk.CTkEntry(controls, placeholder_text="Choose or drop an audio/video file here", height=38)
        self.file_entry.grid(row=0, column=1, sticky="ew", padx=8, pady=16)
        ctk.CTkButton(controls, text="Browse…", width=100, command=self._browse_file).grid(row=0, column=2, padx=(8, 16), pady=16)

        options = ctk.CTkFrame(self, fg_color="transparent")
        options.grid(row=2, column=0, sticky="nsew", padx=24, pady=(4, 12))
        options.grid_columnconfigure(0, weight=1)
        options.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(options, corner_radius=14)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for col in (1, 3):
            top.grid_columnconfigure(col, weight=1)
        ctk.CTkLabel(top, text="Language").grid(row=0, column=0, padx=(16, 7), pady=(13, 4), sticky="w")
        self.language_menu = ctk.CTkOptionMenu(top, values=["বাংলা", "English"], command=self._on_language_change, width=145)
        self.language_menu.grid(row=0, column=1, padx=7, pady=(13, 4), sticky="w")
        ctk.CTkLabel(top, text="AI model").grid(row=0, column=2, padx=(18, 7), pady=(13, 4), sticky="w")
        self.model_menu = ctk.CTkOptionMenu(top, values=["Loading models…"], command=self._on_model_change)
        self.model_menu.grid(row=0, column=3, padx=7, pady=(13, 4), sticky="ew")
        self.language_menu.set("বাংলা")
        self.manage_models_button = ctk.CTkButton(top, text="Add model", width=105, command=self._open_add_model)
        self.manage_models_button.grid(row=0, column=4, padx=(8, 16), pady=(13, 4))
        buttons = ctk.CTkFrame(top, fg_color="transparent")
        buttons.grid(row=1, column=0, columnspan=5, sticky="ew", padx=12, pady=(6, 12))
        self.prepare_model_button = ctk.CTkButton(buttons, text="Download / Validate", command=self._prepare_selected_model, width=155)
        self.prepare_model_button.pack(side="left", padx=4)
        self.update_model_button = ctk.CTkButton(buttons, text="Update from HF", command=self._update_selected_model, width=125, fg_color="transparent", border_width=1)
        self.update_model_button.pack(side="left", padx=4)
        self.reload_models_button = ctk.CTkButton(buttons, text="Reload list", command=self._refresh_models, width=90, fg_color="transparent", border_width=1)
        self.reload_models_button.pack(side="left", padx=4)
        self.rollback_button = ctk.CTkButton(buttons, text="Rollback", command=self._rollback_selected_model, width=90, fg_color="transparent", border_width=1)
        self.rollback_button.pack(side="left", padx=4)
        self.transcribe_button = ctk.CTkButton(buttons, text="Transcribe", command=self._start_transcription, width=150, height=36, font=ctk.CTkFont(weight="bold"))
        self.transcribe_button.pack(side="right", padx=4)
        self.cancel_button = ctk.CTkButton(buttons, text="Cancel", command=self._cancel_transcription, width=100, fg_color="transparent", border_width=1, state="disabled")
        self.cancel_button.pack(side="right", padx=4)

        transcript_frame = ctk.CTkFrame(options, corner_radius=14)
        transcript_frame.grid(row=1, column=0, sticky="nsew")
        transcript_frame.grid_columnconfigure(0, weight=1)
        transcript_frame.grid_rowconfigure(1, weight=1)
        title_row = ctk.CTkFrame(transcript_frame, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 4))
        ctk.CTkLabel(title_row, text="Transcript", font=ctk.CTkFont(size=17, weight="bold")).pack(side="left")
        ctk.CTkLabel(title_row, text="Editable · TXT / DOCX use edited text; SRT keeps original segment timing", text_color=("#687385", "#aab2bf"), font=ctk.CTkFont(size=10)).pack(side="right")
        self.transcript_box = ctk.CTkTextbox(transcript_frame, wrap="word", font=ctk.CTkFont(size=14))
        self.transcript_box.grid(row=1, column=0, sticky="nsew", padx=14, pady=(4, 14))
        self.transcript_box.insert("1.0", "Your transcript will appear here. You can edit it before saving.")

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 18))
        footer.grid_columnconfigure(1, weight=1)
        self.progress = ctk.CTkProgressBar(footer, height=12)
        self.progress.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 7))
        self.progress.set(0)
        self.progress_label = ctk.CTkLabel(footer, text="Ready", anchor="w")
        self.progress_label.grid(row=1, column=0, columnspan=2, sticky="w")
        self.progress_percent = ctk.CTkLabel(footer, text="0%")
        self.progress_percent.grid(row=1, column=2, sticky="e", padx=8)
        self.copy_button = ctk.CTkButton(footer, text="Copy Text", width=100, command=self._copy_text)
        self.copy_button.grid(row=1, column=3, padx=(8, 0))
        exports = ctk.CTkFrame(footer, fg_color="transparent")
        exports.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        self.save_docx_button = ctk.CTkButton(exports, text="Save .DOCX", command=self._save_docx, width=120)
        self.save_docx_button.pack(side="left", padx=(0, 8))
        self.save_txt_button = ctk.CTkButton(exports, text="Save .TXT", command=self._save_txt, width=120)
        self.save_txt_button.pack(side="left", padx=8)
        self.save_srt_button = ctk.CTkButton(exports, text="Save .SRT", command=self._save_srt, width=120)
        self.save_srt_button.pack(side="left", padx=8)
        self.theme_menu = ctk.CTkOptionMenu(exports, values=["System", "Dark", "Light"], command=ctk.set_appearance_mode, width=110)
        self.theme_menu.pack(side="right")
        self._task_controls = [
            self.activate_button, self.manage_models_button, self.prepare_model_button,
            self.update_model_button, self.reload_models_button, self.rollback_button,
            self.transcribe_button, self.cancel_button, self.language_menu, self.model_menu,
        ]

    def _install_drag_drop(self) -> None:
        if not self.drag_drop_enabled or not DND_FILES:
            return
        try:
            # TkinterDnD.require(self) injects the DnD Tcl extension into
            # this CTk root; register the native entry widget as target.
            self.file_entry.drop_target_register(DND_FILES)
            self.file_entry.dnd_bind("<<Drop>>", self._on_drop)
        except Exception:
            self.drag_drop_enabled = False

    def _on_drop(self, event) -> None:
        files = parse_drop_data(event.data, self.tk.splitlist)
        if files:
            self._set_file(files[0])

    def _browse_file(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=SUPPORTED_FILETYPES)
        if path:
            self._set_file(path)

    def _set_file(self, path: str) -> bool:
        candidate = Path(path).expanduser()
        allowed = {".mp3", ".wav", ".m4a", ".ogg", ".mp4", ".mkv", ".mov"}
        if candidate.suffix.lower() not in allowed or not candidate.is_file():
            messagebox.showerror("Unsupported file", "Choose an existing MP3, WAV, M4A, OGG, MP4, MKV or MOV file.", parent=self)
            return False
        self.current_file = str(candidate.resolve())
        self.file_entry.delete(0, "end")
        self.file_entry.insert(0, self.current_file)
        return True
