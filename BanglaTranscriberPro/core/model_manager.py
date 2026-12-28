"""Model-independent, single-resident ASR model manager."""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional, Any

from huggingface_hub import snapshot_download

import config
from core.backends.registry import BackendRegistry
from core.model_registry import ModelRegistry, ModelRegistryError, ModelSpec

ProgressCallback = Optional[Callable[[float, str], None]]


class ModelManagerError(RuntimeError):
    """Base exception for model management failures."""


class ModelNotConfiguredError(ModelManagerError):
    """Raised when a required local model is absent and no repo is configured."""


class InvalidModelFormatError(ModelManagerError):
    """Raised when the selected backend cannot validate a downloaded model."""


@dataclass
class LoadedModel:
    """A small adapter so Transcriber uses one API for every backend."""
    spec: ModelSpec
    backend: Any
    runtime_model: Any

    def transcribe(self, audio_path: str, *, language: str, beam_size: int = 5, **kwargs: Any):
        return self.backend.transcribe(
            self.runtime_model,
            audio_path,
            self.spec,
            language=language,
            beam_size=beam_size,
            **kwargs,
        )


class ModelSession:
    """Short-lived inference handle; never extends model lifetime after exit."""

    def __init__(self, loaded: LoadedModel) -> None:
        self.spec = loaded.spec
        self._backend = loaded.backend
        self._runtime_model = loaded.runtime_model
        self._active = True

    def transcribe(self, audio_path: str, *, language: str, beam_size: int = 5, **kwargs: Any):
        if not self._active or self._runtime_model is None:
            raise RuntimeError("This model session has ended. Acquire a new using_model() session.")
        return self._backend.transcribe(
            self._runtime_model,
            audio_path,
            self.spec,
            language=language,
            beam_size=beam_size,
            **kwargs,
        )

    def close(self) -> None:
        # Invalidate even if a caller accidentally retains the session object.
        self._active = False
        self._runtime_model = None
        self._backend = None


class ModelManager:
    """Owns one loaded model, independently of model format/runtime.

    The manager lock is held through the full inference iterator. This is
    essential because backends such as faster-whisper produce lazy segments.
    """

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        backend_registry: BackendRegistry | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.backends = backend_registry or BackendRegistry()
        self._loaded: LoadedModel | None = None
        self._loaded_language: str | None = None
        self._inference_depth = 0
        self._lock = threading.RLock()

    @property
    def loaded_language(self) -> str | None:
        return self._loaded_language

    @property
    def loaded_model_id(self) -> str | None:
        return self._loaded.spec.id if self._loaded else None

    @staticmethod
    def normalize_language(language: str) -> str:
        value = (language or "").strip().lower()
        aliases = {"bangla": "bn", "বাংলা": "bn", "bengali": "bn", "english": "en"}
        value = aliases.get(value, value)
        if not re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,8})*", value):
            raise ValueError(f"Invalid language code: {language!r}")
        return value

    @staticmethod
    def _is_ct2_model(directory: Path) -> bool:
        """Backward-compatible helper used by conversion checks and tests."""
        required = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")
        return directory.is_dir() and all((directory / name).is_file() for name in required)

    def unload(self) -> None:
        """Release the current backend model before loading another one."""
        with self._lock:
            if self._inference_depth > 0:
                raise ModelManagerError(
                    "Cannot unload or switch models while transcription inference is active."
                )
            loaded = self._loaded
            self._loaded = None
            self._loaded_language = None
            if loaded is not None:
                try:
                    loaded.backend.release(loaded.runtime_model)
                finally:
                    del loaded
            gc.collect()

    @staticmethod
    def read_model_manifest(directory: Path) -> dict[str, Any] | None:
        path = directory / ".btp-model.json"
        try:
            with path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            return value if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    # Backward-compatible alias for existing internal callers.
    _read_model_manifest = read_model_manifest

    def manifest_is_stale(self, spec: ModelSpec, manifest: dict[str, Any] | None) -> bool:
        """Return True when the local manifest no longer matches the catalog spec."""
        if manifest is None:
            return False
        return bool(
            manifest.get("model_id") != spec.id
            or manifest.get("backend") != spec.backend
            or manifest.get("repo_id") != spec.repo_id
            or manifest.get("revision") != spec.revision
        )

    @staticmethod
    def _write_model_manifest(directory: Path, spec: ModelSpec) -> None:
        manifest = {
            "model_id": spec.id,
            "backend": spec.backend,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "compute_type": spec.compute_type,
        }
        path = directory / ".btp-model.json"
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)

    @staticmethod
    def _validate_backend_spec(backend: Any, spec: Any) -> None:
        validator = getattr(backend, "validate_spec", None)
        if callable(validator):
            try:
                validator(spec)
            except ValueError as exc:
                raise ModelManagerError(str(exc)) from exc

    @staticmethod
    def _describe_incompatible_directory(directory: Path, spec: ModelSpec) -> str:
        transformers_markers = (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
        if spec.backend == "faster_whisper" and any((directory / name).is_file() for name in transformers_markers):
            return (
                f"Repository '{spec.repo_id or directory}' contains a Transformers checkpoint, "
                "not a CTranslate2 model required by 'faster_whisper'. Convert it with "
                "tools/convert_hf_to_ct2.py or register it with backend 'transformers_asr'."
            )
        if spec.backend == "transformers_asr" and (directory / "model.bin").is_file():
            return (
                f"Repository '{spec.repo_id or directory}' appears to be a CTranslate2 model, "
                "not a Transformers checkpoint required by 'transformers_asr'. Use backend 'faster_whisper'."
            )
        return (
            f"Repository '{spec.repo_id or directory}' is not compatible with backend '{spec.backend}'. "
            "Choose a repository in the backend's supported format or add a backend adapter."
        )

    def _ensure_model_files(
        self,
        spec: ModelSpec,
        progress_callback: ProgressCallback,
        *,
        force_download: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        backend = self.backends.get(spec.backend)
        self._validate_backend_spec(backend, spec)
        target = spec.model_dir
        valid_local = backend.validate_model(target, spec)
        manifest = self._read_model_manifest(target) if valid_local else None
        manifest_matches = bool(
            manifest
            and manifest.get("model_id") == spec.id
            and manifest.get("backend") == spec.backend
            and manifest.get("repo_id") == spec.repo_id
            and manifest.get("revision") == spec.revision
        )
        # Older Phase 1 installs did not write a model manifest. Preserve their
        # verified local model rather than forcing a multi-GB redownload.
        legacy_local = valid_local and manifest is None
        local_only = valid_local and not spec.repo_id
        if valid_local and not force_download and (manifest_matches or legacy_local or local_only):
            if progress_callback:
                progress_callback(1.0, f"{spec.display_name} is ready")
            return target

        if not spec.repo_id:
            if target.exists():
                raise InvalidModelFormatError(self._describe_incompatible_directory(target, spec))
            raise ModelNotConfiguredError(
                f"The local model '{spec.display_name}' is missing or incomplete at {target}. "
                "Add a compatible Hugging Face repo_id to the user model_catalog.json, "
                "or place a complete model in the configured local_dir."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f"{target.name}.download-tmp")
        backup = target.with_name(f"{target.name}.previous")
        shutil.rmtree(staging, ignore_errors=True)
        if progress_callback:
            progress_callback(0.02, f"Downloading {spec.display_name} from {spec.repo_id}")

        try:
            kwargs: dict[str, Any] = {
                "repo_id": spec.repo_id,
                "local_dir": str(staging),
                "max_workers": 1,
            }
            if spec.revision:
                kwargs["revision"] = spec.revision
            if progress_callback:
                try:
                    from tqdm.auto import tqdm

                    class CallbackTqdm(tqdm):
                        def update(self, amount=1):
                            if cancel_event is not None and cancel_event.is_set():
                                raise ModelManagerError("Model download cancelled by user.")
                            result = super().update(amount)
                            if self.total and progress_callback:
                                fraction = min(0.99, max(0.02, self.n / self.total))
                                progress_callback(fraction, self.desc or f"Downloading {spec.display_name}")
                            return result

                    kwargs["tqdm_class"] = CallbackTqdm
                except ImportError:
                    pass
            snapshot_download(**kwargs)
            if cancel_event is not None and cancel_event.is_set():
                raise ModelManagerError("Model download cancelled by user.")
            if not backend.validate_model(staging, spec):
                raise InvalidModelFormatError(
                    self._describe_incompatible_directory(staging, spec)
                )
            self._write_model_manifest(staging, spec)

            # Transactional replacement: retain the last working model until
            # the validated new snapshot is ready to be promoted.
            shutil.rmtree(backup, ignore_errors=True)
            if target.exists():
                target.replace(backup)
            try:
                staging.replace(target)
            except Exception:
                if backup.exists() and not target.exists():
                    backup.replace(target)
                raise
            # Keep one previous version beside the active model. This enables
            # an explicit rollback without retaining it in RAM.
            if progress_callback:
                progress_callback(1.0, f"{spec.display_name} download complete")
            return target
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not target.exists():
                try:
                    backup.replace(target)
                except OSError:
                    pass
            if isinstance(exc, ModelManagerError):
                raise
            raise ModelManagerError(
                f"Could not download model '{spec.display_name}' from Hugging Face: {exc}. "
                "Check the internet connection, repository access, revision and available disk space."
            ) from exc

    @contextmanager
    def using_model(
        self,
        language: str,
        progress_callback: ProgressCallback = None,
        *,
        model_id: str | None = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        """Hold a single loaded model exclusively for the full inference.

        The yielded session is invalidated on context exit. A caller retaining
        the session cannot accidentally keep an old heavyweight runtime alive
        while a different model is loaded later.
        """
        with self._lock:
            loaded = self.load(language, progress_callback, model_id=model_id,
                               cancel_event=cancel_event)
            session = ModelSession(loaded)
            self._inference_depth += 1
            try:
                yield session
            finally:
                self._inference_depth -= 1
                session.close()

    def load(
        self,
        language: str,
        progress_callback: ProgressCallback = None,
        *,
        model_id: str | None = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> LoadedModel:
        normalized = self.normalize_language(language)
        with self._lock:
            try:
                spec = self.registry.get_for_language(normalized, model_id=model_id)
                backend = self.backends.get(spec.backend)
                self._validate_backend_spec(backend, spec)
            except (ModelRegistryError, ValueError) as exc:
                raise ModelManagerError(str(exc)) from exc

            if self._loaded is not None and self._loaded.spec == spec:
                self._loaded_language = normalized
                return self._loaded

            # Single-resident invariant: unload first, then download/validate/load.
            self.unload()
            model_path = self._ensure_model_files(spec, progress_callback,
                                                  force_download=False,
                                                  cancel_event=cancel_event)
            if progress_callback:
                progress_callback(0.0, f"Loading {spec.display_name} into RAM")
            try:
                runtime_model = backend.load_model(model_path, spec)
            except Exception as exc:
                self.unload()
                raise ModelManagerError(
                    f"Could not load model '{spec.display_name}' using '{spec.backend}': {exc}"
                ) from exc
            self._loaded = LoadedModel(spec=spec, backend=backend, runtime_model=runtime_model)
            self._loaded_language = normalized
            if progress_callback:
                progress_callback(1.0, f"{spec.display_name} loaded")
            return self._loaded

    def list_models(self, language: str | None = None) -> list[ModelSpec]:
        with self._lock:
            return self.registry.list_models(language)

    def prepare_model(
        self,
        model_id: str,
        progress_callback: ProgressCallback = None,
        *,
        force_download: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        """Download/validate a model without loading it into RAM."""
        with self._lock:
            try:
                spec = self.registry.get(model_id)
            except ModelRegistryError as exc:
                raise ModelManagerError(str(exc)) from exc
            if force_download and self._loaded is not None and self._loaded.spec.id == model_id:
                self.unload()
            return self._ensure_model_files(
                spec, progress_callback, force_download=force_download, cancel_event=cancel_event
            )

    def rollback_model(self, model_id: str) -> Path:
        """Swap the last downloaded model revision back into the active slot."""
        with self._lock:
            try:
                spec = self.registry.get(model_id)
                backend = self.backends.get(spec.backend)
            except (ModelRegistryError, ValueError) as exc:
                raise ModelManagerError(str(exc)) from exc
            target = spec.model_dir
            backup = target.with_name(f"{target.name}.previous")
            if not backup.exists() or not backend.validate_model(backup, spec):
                raise ModelManagerError(f"No compatible previous model version is available for '{model_id}'.")
            previous_manifest = self._read_model_manifest(backup)
            if not previous_manifest or previous_manifest.get("backend") != spec.backend:
                raise ModelManagerError("The previous model has no valid version manifest; automatic rollback is unavailable.")
            if previous_manifest.get("model_id") != model_id:
                raise ModelManagerError("The previous model belongs to a different model ID.")
            current_tmp = target.with_name(f"{target.name}.rollback-tmp")
            if current_tmp.exists():
                # This may contain the only copy of a model left by a process
                # interruption. Never delete it automatically, even if both
                # expected paths also exist.
                raise ModelManagerError(
                    f"Cannot roll back '{model_id}' while an interrupted rollback directory exists at {current_tmp}. "
                    "Preserve this directory and inspect the model files before recovery."
                )
            catalog_path = Path(self.registry.catalog_path)
            try:
                original_catalog_bytes = catalog_path.read_bytes()
            except OSError as exc:
                raise ModelManagerError(f"Could not snapshot model catalog before rollback: {exc}") from exc

            self.unload()
            step1_target_to_tmp = False
            step2_backup_to_target = False
            step3_tmp_to_backup = False
            try:
                if target.exists():
                    target.replace(current_tmp)
                    step1_target_to_tmp = True
                backup.replace(target)
                step2_backup_to_target = True
                if step1_target_to_tmp:
                    current_tmp.replace(backup)
                    step3_tmp_to_backup = True
                self.registry.update_model(
                    model_id,
                    repo_id=previous_manifest.get("repo_id"),
                    revision=previous_manifest.get("revision"),
                    compute_type=previous_manifest.get("compute_type", spec.compute_type),
                )
            except Exception as exc:
                # Reverse completed stages in exact reverse order so neither
                # working model directory is ever overwritten or deleted.
                restore_errors: list[str] = []
                try:
                    if step3_tmp_to_backup:
                        if backup.exists() and not current_tmp.exists():
                            backup.replace(current_tmp)
                        if step2_backup_to_target and target.exists() and not backup.exists():
                            target.replace(backup)
                        if step1_target_to_tmp and current_tmp.exists() and not target.exists():
                            current_tmp.replace(target)
                    else:
                        if step2_backup_to_target and target.exists() and not backup.exists():
                            target.replace(backup)
                        if step1_target_to_tmp and current_tmp.exists() and not target.exists():
                            current_tmp.replace(target)
                except Exception as restore_exc:
                    restore_errors.append(f"model-directory restoration: {restore_exc}")

                # update_model() normally uses an atomic catalog replacement,
                # but it can still raise after replacing the file (for example
                # if the final in-memory reload fails). Restore the exact
                # original bytes as well as the model directories.
                try:
                    if not catalog_path.is_file() or catalog_path.read_bytes() != original_catalog_bytes:
                        catalog_path.parent.mkdir(parents=True, exist_ok=True)
                        fd, temporary_name = tempfile.mkstemp(
                            prefix=f".{catalog_path.name}.rollback-",
                            suffix=".tmp",
                            dir=str(catalog_path.parent),
                        )
                        try:
                            with os.fdopen(fd, "wb") as handle:
                                handle.write(original_catalog_bytes)
                                handle.flush()
                                os.fsync(handle.fileno())
                            os.replace(temporary_name, catalog_path)
                        except Exception:
                            try:
                                os.unlink(temporary_name)
                            except OSError:
                                pass
                            raise
                    self.registry.reload()
                except Exception as restore_exc:
                    restore_errors.append(f"model-catalog restoration: {restore_exc}")

                if restore_errors:
                    raise ModelManagerError(
                        f"Rollback failed ({exc}); recovery was incomplete: {'; '.join(restore_errors)}. "
                        "Do not delete the active, previous, or rollback-tmp model directories."
                    ) from exc
                if isinstance(exc, ModelManagerError):
                    raise
                raise ModelManagerError(f"Could not roll back model '{model_id}': {exc}") from exc
            return target

    def reload_catalog(self) -> None:
        with self._lock:
            self.registry.reload()

    def select_model(self, language: str, model_id: str) -> None:
        """Persist a preferred model for the selected language."""
        with self._lock:
            try:
                self.registry.set_default_model(language, model_id)
            except ModelRegistryError as exc:
                raise ModelManagerError(str(exc)) from exc

    def add_model(self, model_definition: dict[str, Any]) -> ModelSpec:
        """Register a compatible model from metadata, without editing code."""
        with self._lock:
            try:
                if not isinstance(model_definition, dict):
                    raise ModelManagerError("Model definition must be a JSON object.")
                backend_id = str(model_definition.get("backend", ""))
                backend = self.backends.get(backend_id)
                default_compute = "float32" if backend_id.strip().lower() == "transformers_asr" else "int8"
                candidate_spec = SimpleNamespace(
                    device=model_definition.get("device", "cpu"),
                    compute_type=model_definition.get("compute_type") or default_compute,
                    task=model_definition.get("task") or "transcribe",
                )
                self._validate_backend_spec(backend, candidate_spec)
                return self.registry.add_model(model_definition)
            except (ModelRegistryError, ValueError) as exc:
                raise ModelManagerError(str(exc)) from exc

    def available_backends(self) -> tuple[str, ...]:
        return self.backends.available()


# A process-wide manager ensures independent Transcriber instances never load
# separate copies of a heavyweight model.
_default_manager = ModelManager()


def get_default_model_manager() -> ModelManager:
    return _default_manager
