"""Inference backend adapters."""
from core.backends.base_backend import BaseASRBackend, BackendInfo, BackendSegment
from core.backends.registry import BackendNotFoundError, BackendRegistry

__all__ = [
    "BaseASRBackend", "BackendInfo", "BackendSegment",
    "BackendNotFoundError", "BackendRegistry",
]
