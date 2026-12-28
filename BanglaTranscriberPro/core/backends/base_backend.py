"""Stable contract implemented by all local ASR inference backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class BackendSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class BackendInfo:
    language: str | None = None
    language_probability: float = 0.0


class BaseASRBackend(ABC):
    """Adapter contract: validate, load and transcribe a local model.

    Backend implementations must load only local files. Model downloads are
    deliberately owned by ModelManager so every backend gets identical,
    transactional/offline model storage behavior.
    """

    backend_id: str

    @abstractmethod
    def validate_model(self, model_dir: Path, spec: Any) -> bool:
        """Return True only when all files required for offline inference exist."""

    @abstractmethod
    def load_model(self, model_dir: Path, spec: Any) -> Any:
        """Load a model from local files only and return its runtime object."""

    @abstractmethod
    def transcribe(
        self,
        model: Any,
        audio_path: str | Path,
        spec: Any,
        *,
        language: str,
        beam_size: int = 5,
        **overrides: Any,
    ) -> tuple[Iterable[Any], BackendInfo]:
        """Return an iterable of timestamped segments and normalized metadata."""

    def validate_spec(self, spec: Any) -> None:
        """Validate model spec compatibility (device, compute_type, task) before download/load."""
        del spec

    def release(self, model: Any) -> None:
        """Release backend-specific resources before another model is loaded."""
        del model

