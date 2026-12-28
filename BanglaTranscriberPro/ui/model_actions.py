"""ModelActionsMixin: part of MainWindow."""
from __future__ import annotations

import threading
from tkinter import filedialog, messagebox
from ui.model_dialog import AddModelDialog
from ui.ui_helpers import model_display_map


class ModelActionsMixin:
    def _language_code(self) -> str:
        return self._language_by_label.get(self.language_menu.get(), "bn")

    def _refresh_models(self) -> None:
        try:
            self.manager.reload_catalog()
            all_specs = self.manager.list_models()
            language_codes = sorted({code for spec in all_specs for code in spec.languages})
            if not language_codes:
                language_codes = ["bn", "en"]
            self._language_label_by_code = {
                code: ("বাংলা" if code == "bn" else "English" if code == "en" else code.upper())
                for code in language_codes
            }
            self._language_by_label = {label: code for code, label in self._language_label_by_code.items()}
            language_labels = list(self._language_by_label)
            self.language_menu.configure(values=language_labels)
            current_language = self._language_code()
            if current_language not in language_codes:
                current_language = language_codes[0]
                self.language_menu.set(self._language_label_by_code[current_language])
            specs = [spec for spec in all_specs if current_language in spec.languages]
        except Exception as exc:
            self._set_status(f"Could not read model catalog: {exc}")
            return
        self._model_labels = model_display_map(specs)
        labels = list(self._model_labels) or ["No model registered for this language"]
        self.model_menu.configure(values=labels)
        if not specs:
            self.model_menu.set(labels[0])
            return
        try:
            default_id = self.manager.registry.get_default_model_id(self._language_code())
        except Exception:
            default_id = specs[0].id
        selected_label = next((label for label, model_id in self._model_labels.items() if model_id == default_id), labels[0])
        self.model_menu.set(selected_label)

    def _selected_model_id(self) -> str | None:
        return self._model_labels.get(self.model_menu.get())

    def _on_language_change(self, _value: str) -> None:
        self._refresh_models()

    def _on_model_change(self, label: str) -> None:
        model_id = self._model_labels.get(label)
        if not model_id:
            return
        try:
            self.manager.select_model(self._language_code(), model_id)
            self._set_status(f"Default model selected: {model_id}")
        except Exception as exc:
            messagebox.showerror("Model selection failed", str(exc), parent=self)

    def _open_add_model(self) -> None:
        AddModelDialog(self, self.manager, self._on_model_added)

    def _on_model_added(self, language: str, model_id: str) -> None:
        self._refresh_models()
        target_language_label = self._language_label_by_code.get(language)
        if target_language_label:
            self.language_menu.set(target_language_label)
            self._refresh_models()
        label = next((key for key, value in self._model_labels.items() if value == model_id), None)
        if label:
            self.model_menu.set(label)

    def _prepare_selected_model(self) -> None:
        self._prepare_model(force_download=False)

    def _update_selected_model(self) -> None:
        spec_id = self._selected_model_id()
        if not spec_id:
            return
        if not messagebox.askyesno(
            "Update model from Hugging Face",
            "Download and validate the configured repository revision? This may use several gigabytes of disk and bandwidth. The previous working model will be retained for rollback.",
            parent=self,
        ):
            return
        self._prepare_model(force_download=True)

    def _prepare_model(self, *, force_download: bool) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            messagebox.showwarning("Select a model", "Choose or add a model first.", parent=self)
            return
        spec = self.manager.registry.get(model_id)
        action = "Updating" if force_download else "Preparing"
        self._cancel_event = threading.Event()

        def on_cancel() -> None:
            self._cancel_event.set()

        self._begin_task(f"{action} {spec.display_name}", dialog=True, task_type="model_prepare", cancel_callback=on_cancel)

        def work() -> None:
            try:
                path = self.manager.prepare_model(
                    model_id,
                    self._queue_progress,
                    force_download=force_download,
                    cancel_event=self._cancel_event,
                )
                self._events.put(("success", f"Model is ready for offline use: {path}"))
            except Exception as exc:
                self._events.put(("error", str(exc)))
            finally:
                self._events.put(("task_finished", None))

        threading.Thread(target=work, name="BTP-Model-Prepare", daemon=True).start()

    def _rollback_selected_model(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            return
        if not messagebox.askyesno("Rollback model", "Restore the previous downloaded version of this model?", parent=self):
            return
        self._begin_task("Rolling back model version", task_type="rollback")

        def work() -> None:
            try:
                path = self.manager.rollback_model(model_id)
                self._events.put(("success", f"Previous model version restored: {path}"))
            except Exception as exc:
                self._events.put(("error", str(exc)))
            finally:
                self._events.put(("task_finished", None))

        threading.Thread(target=work, name="BTP-Model-Rollback", daemon=True).start()
