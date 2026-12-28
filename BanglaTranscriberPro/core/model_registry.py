"""Editable model catalog and per-language model preferences.

Built-in defaults are shipped with the app. User edits live in LocalAppData,
so a software update does not overwrite custom model entries or selections.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import config


class ModelRegistryError(RuntimeError):
    pass


_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    repo_id: str | None
    revision: str | None
    backend: str
    languages: tuple[str, ...]
    task: str = "transcribe"
    compute_type: str = "int8"
    device: str = "cpu"
    local_dir: str | None = None
    initial_prompt: str = ""
    backend_options: dict[str, Any] = field(default_factory=dict)
    cpu_threads: int = config.CPU_THREADS

    @property
    def model_dir(self) -> Path:
        folder = self.local_dir if self.local_dir is not None else self.id
        if not isinstance(folder, str) or not folder.strip():
            raise ModelRegistryError(f"Unsafe local_dir for model '{self.id}'.")
        # Never allow a catalog value to escape or overwrite the models root directory.
        path = Path(folder)
        if path.is_absolute() or not path.parts or any(part in {".", "..", ""} for part in path.parts):
            raise ModelRegistryError(f"Unsafe local_dir for model '{self.id}'.")
        resolved = (config.MODEL_DIR / path).resolve()
        root = config.MODEL_DIR.resolve()
        if resolved == root or root not in resolved.parents:
            raise ModelRegistryError(f"Model '{self.id}' points outside the models directory.")
        return resolved


class ModelRegistry:
    def __init__(
        self,
        catalog_path: str | Path | None = None,
        preferences_path: str | Path | None = None,
        *,
        defaults_path: str | Path | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path or config.USER_MODEL_CATALOG_PATH)
        self.preferences_path = Path(preferences_path or config.MODEL_PREFERENCES_PATH)
        self.defaults_path = Path(defaults_path or config.BUILTIN_MODEL_CATALOG_PATH)
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.catalog_path.exists():
            self._atomic_write(self.catalog_path, self._read_json(self.defaults_path))
        self._models: dict[str, ModelSpec] = {}
        self._default_models: dict[str, str] = {}
        self.reload()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except FileNotFoundError:
            raise ModelRegistryError(f"Model catalog not found: {path}")
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(f"Could not read model catalog '{path}': {exc}") from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ModelRegistryError(f"Unsupported or invalid model catalog: {path}")
        return data

    @staticmethod
    def _atomic_write(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _normalize_language(value: str) -> str:
        aliases = {"bangla": "bn", "bengali": "bn", "বাংলা": "bn", "english": "en"}
        language = aliases.get((value or "").strip().lower(), (value or "").strip().lower())
        if not language or not re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,8})*", language):
            raise ModelRegistryError(f"Invalid language code: {value!r}")
        return language

    def reload(self) -> None:
        data = self._read_json(self.catalog_path)
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raise ModelRegistryError("The model catalog 'models' entry must be a JSON array.")
        models: dict[str, ModelSpec] = {}
        for raw in raw_models:
            if not isinstance(raw, dict):
                raise ModelRegistryError("Every item in 'models' must be a JSON object.")
            model_id = str(raw.get("id", "")).strip()
            if not _MODEL_ID_RE.fullmatch(model_id):
                raise ModelRegistryError(f"Invalid model ID: {model_id!r}")
            if model_id in models:
                raise ModelRegistryError(f"Duplicate model ID: {model_id}")
            backend = str(raw.get("backend", "")).strip().lower()
            if not backend:
                raise ModelRegistryError(f"Model '{model_id}' has no backend.")
            raw_languages = raw.get("languages")
            if not isinstance(raw_languages, list):
                raise ModelRegistryError(f"Model '{model_id}' languages must be a JSON array.")
            languages = tuple(self._normalize_language(str(item)) for item in raw_languages)
            if not languages:
                raise ModelRegistryError(f"Model '{model_id}' must declare at least one language.")
            device = str(raw.get("device", "cpu")).strip().lower()
            if device != "cpu":
                raise ModelRegistryError(
                    f"Model '{model_id}' requests device '{device}'; this product is CPU-only."
                )
            backend_options = raw.get("backend_options") or {}
            if not isinstance(backend_options, dict):
                raise ModelRegistryError(f"backend_options for model '{model_id}' must be a JSON object.")
            raw_threads = raw.get("cpu_threads", config.CPU_THREADS)
            if isinstance(raw_threads, bool):
                raise ModelRegistryError(f"Invalid cpu_threads for model '{model_id}'.")
            try:
                cpu_threads = max(1, min(8, int(raw_threads)))
            except (TypeError, ValueError) as exc:
                raise ModelRegistryError(f"Invalid cpu_threads for model '{model_id}'.") from exc
            repo_id = raw.get("repo_id")
            revision_value = raw.get("revision")
            # Preserve Phase 1 environment-variable overrides for built-in IDs.
            if model_id == "bangla-whisper-large-v3-turbo-ct2":
                repo_id = config.BANGLA_MODEL_REPO_ID or repo_id
                revision_value = config.BANGLA_MODEL_REVISION or revision_value
            elif model_id == "english-whisper-large-v3-turbo-ct2":
                repo_id = config.ENGLISH_MODEL_REPO_ID or repo_id
                revision_value = config.ENGLISH_MODEL_REVISION or revision_value
            if repo_id is not None and (not isinstance(repo_id, str) or not repo_id.strip()):
                raise ModelRegistryError(f"Invalid repo_id for model '{model_id}'.")
            local_dir = raw.get("local_dir")
            default_compute = "float32" if backend == "transformers_asr" else "int8"
            spec = ModelSpec(
                id=model_id,
                display_name=str(raw.get("display_name") or model_id),
                repo_id=repo_id.strip() if isinstance(repo_id, str) else None,
                revision=str(revision_value) if revision_value else None,
                backend=backend,
                languages=languages,
                task=str(raw.get("task") or "transcribe"),
                compute_type=str(raw.get("compute_type") or default_compute),
                device=device,
                local_dir=str(local_dir) if local_dir is not None else None,
                initial_prompt=str(raw.get("initial_prompt") or ""),
                backend_options=dict(backend_options),
                cpu_threads=cpu_threads,
            )
            # Evaluate path now to reject traversal in a catalog before download.
            _ = spec.model_dir
            models[model_id] = spec
        if not models:
            raise ModelRegistryError("The model catalog contains no models.")

        raw_defaults = data.get("default_models")
        if raw_defaults is not None and not isinstance(raw_defaults, dict):
            raise ModelRegistryError("The model catalog 'default_models' entry must be a JSON object.")
        defaults = {}
        for language, model_id in (raw_defaults or {}).items():
            lang = self._normalize_language(language)
            if model_id not in models or lang not in models[model_id].languages:
                raise ModelRegistryError(f"Default model '{model_id}' is invalid for language '{lang}'.")
            defaults[lang] = model_id
        self._models = models
        self._default_models = defaults

    def list_models(self, language: str | None = None) -> list[ModelSpec]:
        if language is None:
            return sorted(self._models.values(), key=lambda item: item.display_name.casefold())
        lang = self._normalize_language(language)
        return sorted(
            (item for item in self._models.values() if lang in item.languages),
            key=lambda item: item.display_name.casefold(),
        )

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise ModelRegistryError(f"Unknown model ID: {model_id}") from exc

    def get_default_model_id(self, language: str) -> str:
        lang = self._normalize_language(language)
        prefs = self._read_preferences()
        model_id = prefs.get(lang) or self._default_models.get(lang)
        if not model_id:
            raise ModelRegistryError(f"No default model configured for language '{lang}'.")
        spec = self.get(model_id)
        if lang not in spec.languages:
            raise ModelRegistryError(f"Model '{model_id}' does not support '{lang}'.")
        return model_id

    def get_for_language(self, language: str, model_id: str | None = None) -> ModelSpec:
        lang = self._normalize_language(language)
        selected_id = model_id or self.get_default_model_id(lang)
        spec = self.get(selected_id)
        if lang not in spec.languages:
            raise ModelRegistryError(f"Model '{selected_id}' does not support '{lang}'.")
        return spec

    def set_default_model(self, language: str, model_id: str) -> None:
        lang = self._normalize_language(language)
        spec = self.get(model_id)
        if lang not in spec.languages:
            raise ModelRegistryError(f"Model '{model_id}' does not support '{lang}'.")
        prefs = self._read_preferences()
        prefs[lang] = model_id
        self._atomic_write(self.preferences_path, prefs)

    def add_model(self, model: dict[str, Any]) -> ModelSpec:
        """Add/update a model using metadata only; no Python code changes needed."""
        if not isinstance(model, dict):
            raise ModelRegistryError("Model definition must be a JSON object.")
        data = self._read_json(self.catalog_path)
        items = data.setdefault("models", [])
        model_id = str(model.get("id", "")).strip()
        items = [item for item in items if str(item.get("id", "")).strip() != model_id]
        items.append(model)
        data["models"] = items
        # Validate the complete candidate catalog before replacing the active file.
        fd, name = tempfile.mkstemp(prefix="catalog-check-", suffix=".json", dir=self.catalog_path.parent)
        os.close(fd)
        candidate = Path(name)
        try:
            self._atomic_write(candidate, data)
            old_path = self.catalog_path
            self.catalog_path = candidate
            try:
                self.reload()
                result = self.get(model_id)
            finally:
                self.catalog_path = old_path
        finally:
            candidate.unlink(missing_ok=True)
        self._atomic_write(self.catalog_path, data)
        self.reload()
        return result

    def update_model(self, model_id: str, **changes: Any) -> ModelSpec:
        """Update selected metadata fields while validating atomically."""
        allowed = {"repo_id", "revision", "display_name", "compute_type", "initial_prompt", "backend_options"}
        unknown = set(changes) - allowed
        if unknown:
            raise ModelRegistryError(f"Unsupported model fields: {', '.join(sorted(unknown))}")
        data = self._read_json(self.catalog_path)
        found = False
        for item in data.get("models", []):
            if item.get("id") == model_id:
                item.update(changes)
                found = True
                break
        if not found:
            raise ModelRegistryError(f"Unknown model ID: {model_id}")

        fd, name = tempfile.mkstemp(prefix="catalog-check-", suffix=".json", dir=self.catalog_path.parent)
        os.close(fd)
        candidate = Path(name)
        try:
            self._atomic_write(candidate, data)
            original = self.catalog_path
            self.catalog_path = candidate
            try:
                self.reload()
                updated = self.get(model_id)
            finally:
                self.catalog_path = original
        finally:
            candidate.unlink(missing_ok=True)
        self._atomic_write(self.catalog_path, data)
        self.reload()
        return updated

    def _read_preferences(self) -> dict[str, str]:
        if not self.preferences_path.exists():
            return {}
        try:
            with self.preferences_path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            # Preferences are recoverable: fall back to shipped defaults.
            return {}
