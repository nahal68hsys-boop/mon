"""Backend registration and optional third-party adapter discovery."""
from __future__ import annotations

from importlib.metadata import entry_points
from typing import Callable

from core.backends.base_backend import BaseASRBackend
from core.backends.faster_whisper_backend import FasterWhisperBackend
from core.backends.transformers_asr_backend import TransformersASRBackend


class BackendNotFoundError(ValueError):
    pass


class BackendRegistry:
    def __init__(self, *, discover_plugins: bool = True) -> None:
        self._factories: dict[str, Callable[[], BaseASRBackend]] = {}
        self._instances: dict[str, BaseASRBackend] = {}
        self._plugin_errors: dict[str, str] = {}
        self.register("faster_whisper", FasterWhisperBackend)
        self.register("transformers_asr", TransformersASRBackend)
        if discover_plugins:
            self.discover_plugins()

    def register(self, backend_id: str, factory: Callable[[], BaseASRBackend]) -> None:
        normalized = backend_id.strip().lower()
        if not normalized or not normalized.replace("_", "").isalnum():
            raise ValueError("Backend ID may contain only letters, numbers and underscores.")
        self._factories[normalized] = factory
        self._instances.pop(normalized, None)

    def discover_plugins(self) -> None:
        """Load installed adapters exposed under banglatranscriber.backends."""
        try:
            try:
                points = entry_points(group="banglatranscriber.backends")
            except TypeError:  # Python 3.10 compatibility for development installs
                points = entry_points().get("banglatranscriber.backends", [])
        except Exception as exc:
            self._plugin_errors["__discovery__"] = str(exc)
            return
        for point in points:
            normalized_name = point.name.strip().lower()
            if normalized_name not in self._factories:
                try:
                    loaded = point.load()
                    if not callable(loaded):
                        raise TypeError(f"Plugin '{normalized_name}' entry point is not callable.")
                    self.register(normalized_name, loaded)
                    self._plugin_errors.pop(normalized_name, None)
                except Exception as exc:
                    # An optional broken plugin must not prevent the built-in
                    # Bangla/English models from starting.
                    self._plugin_errors[normalized_name] = str(exc)

    def get(self, backend_id: str) -> BaseASRBackend:
        key = backend_id.strip().lower()
        if key not in self._factories:
            detail = self._plugin_errors.get(key)
            message = (
                f"Backend plugin '{key}' failed to load: {detail}"
                if detail else
                f"Backend '{key}' is not installed. Install its optional dependency or plugin."
            )
            raise BackendNotFoundError(message)
        if key not in self._instances:
            try:
                self._instances[key] = self._factories[key]()
            except Exception as exc:
                self._plugin_errors[key] = str(exc)
                raise BackendNotFoundError(f"Backend plugin '{key}' failed to load: {exc}") from exc
        return self._instances[key]

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def plugin_errors(self) -> dict[str, str]:
        """Return optional backend plugin import failures for diagnostics."""
        return dict(self._plugin_errors)
