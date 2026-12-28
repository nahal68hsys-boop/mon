"""Pytest configuration and shared fixtures for BanglaTranscriberPro tests.

Test isolation
--------------
``isolate_trial_registry`` runs for every test and sets
``security.trial_tracker.winreg`` to ``None`` so ordinary unit tests never
read or write the real Windows registry under
HKCU\\Software\\BanglaTranscriberPro.

Why this matters
----------------
On Windows ``winreg`` is the real module, so
``TrialStore._read_registry()`` would open the machine's registry and find a
stale, DPAPI-encrypted trial record left by a previous run (bound to a
different device/machine) and raise ``DeviceIdMismatch``. On Linux
``import winreg`` fails (``winreg is None``), which is why those same tests
pass locally but failed on Windows CI.

This fixture does NOT weaken production fail-closed behavior: a real Windows
machine keeps the real ``winreg`` module. Tests that intentionally exercise
the registry (``tests/test_trial_tracker.py``) monkeypatch ``winreg`` to a
fake themselves, which overrides this autouse fixture.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolate_trial_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from the real Windows trial registry."""
    import security.trial_tracker as trial_module

    monkeypatch.setattr(trial_module, "winreg", None)
