"""Dialog for registering a Hugging Face ASR model in the user catalog."""
from __future__ import annotations

import re
from tkinter import messagebox
from typing import Callable

try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover
    ctk = None

from core.model_manager import ModelManager


if ctk is not None:
    class AddModelDialog(ctk.CTkToplevel):
        def __init__(self, master, manager: ModelManager, on_added: Callable[[str, str], None]) -> None:
            super().__init__(master)
            self.title("Add Hugging Face Model")
            self.geometry("700x700")
            self.resizable(False, False)
            self.transient(master)
            self.grab_set()
            self.manager = manager
            self.on_added = on_added
            self.entries: dict[str, object] = {}

            body = ctk.CTkScrollableFrame(self, label_text="Register a Hugging Face ASR model")
            body.pack(fill="both", expand=True, padx=14, pady=14)
            ctk.CTkLabel(body, text="Add a model repository", font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=10, pady=(8, 4))
            ctk.CTkLabel(body, text="The repository must match the selected backend format. It will be downloaded and validated before use.", wraplength=620, justify="left").pack(anchor="w", padx=10, pady=(0, 12))

            self._field(body, "Model ID", "e.g. bangla-next")
            self._field(body, "Display name", "e.g. New Bangla Whisper")
            self._field(body, "Hugging Face repo ID", "owner/repository")
            self._field(body, "Revision (optional)", "Commit hash or branch")
            self._field(body, "Languages (comma separated)", "bn or bn,en", default="bn")

            ctk.CTkLabel(body, text="Backend").pack(anchor="w", padx=10, pady=(8, 2))
            backend_values = list(manager.available_backends())
            self.backend_menu = ctk.CTkOptionMenu(body, values=backend_values or ["faster_whisper"], command=self._on_backend_change)
            self.backend_menu.pack(fill="x", padx=10, pady=(0, 8))
            default_backend = "faster_whisper" if "faster_whisper" in backend_values else (backend_values[0] if backend_values else "faster_whisper")
            self.backend_menu.set(default_backend)
            self._compute_type = "int8" if default_backend == "faster_whisper" else "float32"

            ctk.CTkLabel(body, text="Compute type").pack(anchor="w", padx=10, pady=(8, 2))
            self.compute_menu = ctk.CTkOptionMenu(body, values=self._compute_types_for(default_backend), command=self._on_compute_change)
            self.compute_menu.pack(fill="x", padx=10, pady=(0, 8))
            self.compute_menu.set(self._compute_type)

            self.default_var = ctk.StringVar(value="true")
            ctk.CTkCheckBox(body, text="Make this the default model for the first listed language", variable=self.default_var, onvalue="true", offvalue="false").pack(anchor="w", padx=10, pady=8)

            ctk.CTkLabel(body, text="Registered models", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(16, 4))
            self.model_list = ctk.CTkTextbox(body, height=120, font=ctk.CTkFont(size=12))
            self.model_list.pack(fill="x", padx=10, pady=(0, 8))
            self._refresh_model_list()

            self.error_label = ctk.CTkLabel(body, text="", text_color="#dc2626", wraplength=620, justify="left")
            self.error_label.pack(fill="x", padx=10, pady=4)
            ctk.CTkButton(body, text="Add Model", height=40, command=self._submit).pack(fill="x", padx=10, pady=(8, 16))

        def _compute_types_for(self, backend: str) -> list[str]:
            if backend == "transformers_asr":
                return ["float32", "bfloat16", "auto", "default"]
            return ["int8", "int8_float32", "float32", "auto", "default"]

        def _on_backend_change(self, backend: str) -> None:
            types = self._compute_types_for(backend)
            self.compute_menu.configure(values=types)
            if self._compute_type not in types:
                self._compute_type = types[0]
            self.compute_menu.set(self._compute_type)

        def _on_compute_change(self, value: str) -> None:
            self._compute_type = value

        def _validate_backend_compute(self, backend: str, compute_type: str) -> str | None:
            """Return an error message if the backend/compute combination is unsupported."""
            if backend == "transformers_asr" and compute_type == "int8":
                return ("Backend 'transformers_asr' does not support CPU INT8 quantization. "
                        "Set compute type to 'float32' (or 'bfloat16'/'auto'), or convert the "
                        "model to CTranslate2 INT8 for 'faster_whisper'.")
            return None

        def _field(self, parent, label: str, placeholder: str, default: str = "") -> None:
            ctk.CTkLabel(parent, text=label).pack(anchor="w", padx=10, pady=(8, 2))
            entry = ctk.CTkEntry(parent, placeholder_text=placeholder, height=36)
            entry.pack(fill="x", padx=10)
            if default:
                entry.insert(0, default)
            self.entries[label] = entry

        def _value(self, label: str) -> str:
            return self.entries[label].get().strip()

        def _refresh_model_list(self) -> None:
            try:
                specs = self.manager.list_models()
            except Exception:
                specs = []
            lines = []
            for spec in specs:
                lines.append(f"  {spec.id}  ·  {spec.backend}  ·  {spec.compute_type}  ·  {', '.join(spec.languages)}")
            text = "\n".join(lines) if lines else "(no models registered)"
            self.model_list.configure(state="normal")
            self.model_list.delete("1.0", "end")
            self.model_list.insert("1.0", text)
            self.model_list.configure(state="disabled")

        def _submit(self) -> None:
            model_id = self._value("Model ID")
            name = self._value("Display name")
            repo_id = self._value("Hugging Face repo ID")
            revision = self._value("Revision (optional)") or None
            languages = [item.strip().lower() for item in self._value("Languages (comma separated)").split(",") if item.strip()]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", model_id):
                self.error_label.configure(text="Model ID must use 1–80 letters, numbers, dots, underscores or hyphens.")
                return
            if not name or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
                self.error_label.configure(text="Enter a display name and a valid owner/repository ID.")
                return
            if not languages:
                self.error_label.configure(text="Enter at least one language code, for example bn.")
                return
            backend = self.backend_menu.get()
            compute_error = self._validate_backend_compute(backend, self._compute_type)
            if compute_error:
                self.error_label.configure(text=compute_error)
                return
            # Backend-specific options: Faster-Whisper uses VAD filtering;
            # Transformers does not and must not receive FW-specific settings.
            if backend == "transformers_asr":
                backend_options = {}
            else:
                backend_options = {
                    "vad_filter": True,
                    "vad_parameters": {"min_silence_duration_ms": 500},
                }
            definition = {
                "id": model_id,
                "display_name": name,
                "repo_id": repo_id,
                "revision": revision,
                "backend": backend,
                "languages": languages,
                "task": "transcribe",
                "compute_type": self._compute_type,
                "device": "cpu",
                "local_dir": model_id,
                "initial_prompt": "",
                "backend_options": backend_options,
            }
            try:
                self.manager.add_model(definition)
                language = languages[0]
                if self.default_var.get() == "true":
                    self.manager.select_model(language, model_id)
            except Exception as exc:
                self.error_label.configure(text=str(exc))
                return
            messagebox.showinfo("Model registered", f"{name} was added to your local model catalog. Download it before selecting it for offline use.", parent=self)
            self._refresh_model_list()
            self.on_added(language, model_id)
            self.destroy()
else:
    class AddModelDialog:  # pragma: no cover
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("CustomTkinter is not installed. Run: pip install -r requirements.txt")
