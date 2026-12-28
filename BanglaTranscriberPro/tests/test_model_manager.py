from pathlib import Path

import pytest
from types import SimpleNamespace

from core.model_manager import ModelManager, InvalidModelFormatError
from core.model_registry import ModelSpec
import config
import threading


def test_language_aliases():
    assert ModelManager.normalize_language("বাংলা") == "bn"
    assert ModelManager.normalize_language("Bengali") == "bn"
    assert ModelManager.normalize_language("English") == "en"
    assert ModelManager.normalize_language("fr") == "fr"
    assert ModelManager.normalize_language("zh-Hans-CN") == "zh-hans-cn"
    with pytest.raises(ValueError):
        ModelManager.normalize_language("French")


def test_ct2_format_requires_model_bin_and_config(tmp_path):
    folder = tmp_path / "ct2"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"weights")
    assert not ModelManager._is_ct2_model(folder)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert ModelManager._is_ct2_model(folder)


def test_backend_registry_keeps_builtins_when_optional_plugin_fails(monkeypatch):
    import core.backends.registry as backend_module
    from core.backends.registry import BackendRegistry, BackendNotFoundError

    class BrokenEntryPoint:
        name = "broken_asr"
        def load(self):
            raise ImportError("optional native library missing")

    monkeypatch.setattr(backend_module, "entry_points", lambda **_kwargs: [BrokenEntryPoint()])
    registry = BackendRegistry(discover_plugins=True)
    assert "faster_whisper" in registry.available()
    assert "broken_asr" in registry.plugin_errors()
    with pytest.raises(BackendNotFoundError, match="failed to load"):
        registry.get("broken_asr")


def test_model_download_cancellation_cleans_staging(tmp_path, monkeypatch):
    """Defect C: a cancellation set before/during download aborts and cleans staging."""
    original_model_dir = config.MODEL_DIR
    config.MODEL_DIR = tmp_path / "models"
    try:
        spec = ModelSpec(
            id="cancel-model", display_name="Cancel Model", repo_id="user/cancel-model",
            backend="faster_whisper", languages=("bn",), task="transcribe",
            compute_type="int8", device="cpu", local_dir="cancel-model",
            revision=None,
        )
        manager = ModelManager()
        cancel_event = threading.Event()
        cancel_event.set()  # cancellation requested before download completes

        fake_backend = SimpleNamespace(validate_model=lambda target, spec: False)
        manager.backends.get = lambda backend_id: fake_backend

        monkeypatch.setattr(
            "core.model_manager.snapshot_download",
            lambda **kwargs: None,  # download "completes" immediately
        )

        staging = spec.model_dir.with_name(f"{spec.model_dir.name}.download-tmp")

        with pytest.raises(Exception, match="cancelled"):
            manager._ensure_model_files(spec, None, cancel_event=cancel_event)

        assert not staging.exists(), "Download staging directory must be removed on cancellation"
    finally:
        config.MODEL_DIR = original_model_dir
