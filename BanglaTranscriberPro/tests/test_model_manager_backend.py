import json
from pathlib import Path

import config
from core.model_manager import ModelManager
from core.model_registry import ModelRegistry


class FakeBackend:
    backend_id = "fake"

    def __init__(self):
        self.loaded = []
        self.released = []

    def validate_model(self, path, spec):
        return (path / "fake.model").is_file()

    def load_model(self, path, spec):
        model = {"id": spec.id}
        self.loaded.append(model)
        return model

    def release(self, model):
        self.released.append(model["id"])

    def transcribe(self, model, audio_path, spec, *, language, beam_size=5, **kwargs):
        return iter([]), type("Info", (), {"language": language, "language_probability": 1.0})()


class FakeBackendRegistry:
    def __init__(self, backend):
        self.backend = backend

    def get(self, backend_id):
        assert backend_id == "fake"
        return self.backend

    def available(self):
        return ("fake",)


def test_manager_unloads_before_loading_selected_backend_model(tmp_path, monkeypatch):
    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    (model_root / "bn-a").mkdir(parents=True)
    (model_root / "bn-b").mkdir(parents=True)
    (model_root / "bn-a" / "fake.model").write_bytes(b"a")
    (model_root / "bn-b" / "fake.model").write_bytes(b"b")

    catalog = tmp_path / "catalog.json"
    data = {
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [
            {"id": "bn-a", "display_name": "A", "repo_id": None, "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"},
            {"id": "bn-b", "display_name": "B", "repo_id": None, "backend": "fake", "languages": ["bn"], "local_dir": "bn-b"},
        ],
    }
    catalog.write_text(json.dumps(data), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    backend = FakeBackend()
    manager = ModelManager(registry, FakeBackendRegistry(backend))

    with manager.using_model("bn") as first:
        assert first.spec.id == "bn-a"
        first.transcribe("clip.wav", language="bn")
    assert manager.loaded_model_id == "bn-a"
    import pytest
    with pytest.raises(RuntimeError, match="session has ended"):
        first.transcribe("clip.wav", language="bn")

    with manager.using_model("bn", model_id="bn-b") as second:
        assert second.spec.id == "bn-b"
    assert backend.released == ["bn-a"]
    assert [item["id"] for item in backend.loaded] == ["bn-a", "bn-b"]
    assert manager.loaded_model_id == "bn-b"

    manager.unload()
    assert backend.released == ["bn-a", "bn-b"]


def test_manager_rollback_restores_previous_revision(tmp_path, monkeypatch):
    import json

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    active = model_root / "bn-a"
    previous = model_root / "bn-a.previous"
    active.mkdir(parents=True)
    previous.mkdir(parents=True)
    (active / "fake.model").write_bytes(b"new")
    (previous / "fake.model").write_bytes(b"old")
    (active / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "new", "compute_type": "int8"
    }), encoding="utf-8")
    (previous / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "old", "compute_type": "int8"
    }), encoding="utf-8")

    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [{
            "id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "new",
            "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"
        }]
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    manager = ModelManager(registry, FakeBackendRegistry(FakeBackend()))

    manager.rollback_model("bn-a")
    assert (active / "fake.model").read_bytes() == b"old"
    assert (previous / "fake.model").read_bytes() == b"new"
    assert registry.get("bn-a").revision == "old"


def test_prepare_refreshes_changed_revision_transactionally(tmp_path, monkeypatch):
    import json
    import core.model_manager as manager_module

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    target = model_root / "bn-a"
    target.mkdir(parents=True)
    (target / "fake.model").write_bytes(b"old")
    (target / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "v1", "compute_type": "int8"
    }), encoding="utf-8")

    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [{
            "id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "v2",
            "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"
        }]
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    backend = FakeBackend()
    manager = ModelManager(registry, FakeBackendRegistry(backend))
    captured = {}

    def fake_snapshot_download(**kwargs):
        captured.update(kwargs)
        staging = Path(kwargs["local_dir"])
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "fake.model").write_bytes(b"new")
        return str(staging)

    monkeypatch.setattr(manager_module, "snapshot_download", fake_snapshot_download)
    result = manager.prepare_model("bn-a")
    assert result == target
    assert captured["revision"] == "v2"
    assert (target / "fake.model").read_bytes() == b"new"
    assert (target / ".btp-model.json").is_file()
    assert (target.with_name("bn-a.previous") / "fake.model").read_bytes() == b"old"


def test_invalid_refresh_keeps_the_current_model_untouched(tmp_path, monkeypatch):
    import json
    import pytest
    import core.model_manager as manager_module
    from core.model_manager import ModelManagerError

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    target = model_root / "bn-a"
    target.mkdir(parents=True)
    (target / "fake.model").write_bytes(b"known-good")
    (target / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "v1", "compute_type": "int8"
    }), encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1, "default_models": {"bn": "bn-a"},
        "models": [{"id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "v2", "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"}]
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    manager = ModelManager(registry, FakeBackendRegistry(FakeBackend()))

    def invalid_snapshot(**kwargs):
        staging = Path(kwargs["local_dir"])
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "README.md").write_text("not a compatible model", encoding="utf-8")
        return str(staging)

    monkeypatch.setattr(manager_module, "snapshot_download", invalid_snapshot)
    with pytest.raises(ModelManagerError, match="not compatible"):
        manager.prepare_model("bn-a")
    assert (target / "fake.model").read_bytes() == b"known-good"
    assert not target.with_name("bn-a.previous").exists()
    assert not target.with_name("bn-a.download-tmp").exists()


def test_same_model_id_with_changed_catalog_revision_reloads_model(tmp_path, monkeypatch):
    import json
    import core.model_manager as manager_module

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    target = model_root / "bn-a"
    target.mkdir(parents=True)
    (target / "fake.model").write_bytes(b"v1")
    (target / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "v1", "compute_type": "int8"
    }), encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1, "default_models": {"bn": "bn-a"},
        "models": [{"id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "v1", "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"}]
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    backend = FakeBackend()
    manager = ModelManager(registry, FakeBackendRegistry(backend))
    with manager.using_model("bn") as session_v1:
        assert session_v1.spec.revision == "v1"

    registry.update_model("bn-a", revision="v2")
    def fake_snapshot_download(**kwargs):
        staging = Path(kwargs["local_dir"])
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "fake.model").write_bytes(b"v2")
        return str(staging)
    monkeypatch.setattr(manager_module, "snapshot_download", fake_snapshot_download)

    with manager.using_model("bn") as session_v2:
        assert session_v2.spec.revision == "v2"
    assert (target / "fake.model").read_bytes() == b"v2"
    assert backend.released == ["bn-a"]
    assert len(backend.loaded) == 2


def test_manager_blocks_model_switch_during_active_inference(tmp_path, monkeypatch):
    import pytest
    from core.model_manager import ModelManagerError

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    (model_root / "bn-a").mkdir(parents=True)
    (model_root / "bn-b").mkdir(parents=True)
    (model_root / "bn-a" / "fake.model").write_bytes(b"a")
    (model_root / "bn-b" / "fake.model").write_bytes(b"b")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [
            {"id": "bn-a", "display_name": "A", "repo_id": None, "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"},
            {"id": "bn-b", "display_name": "B", "repo_id": None, "backend": "fake", "languages": ["bn"], "local_dir": "bn-b"},
        ],
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    manager = ModelManager(registry, FakeBackendRegistry(FakeBackend()))

    with manager.using_model("bn"):
        with pytest.raises(ModelManagerError, match="inference is active"):
            manager.load("bn", model_id="bn-b")
        with pytest.raises(ModelManagerError, match="inference is active"):
            manager.unload()


def test_manager_rejects_unsupported_compute_type_and_transformers_for_ct2(tmp_path, monkeypatch):
    import pytest
    import core.model_manager as manager_module
    from core.backends.registry import BackendRegistry
    from core.model_manager import InvalidModelFormatError, ModelManagerError

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [{
            "id": "bn-a", "display_name": "A", "repo_id": "org/tf-only",
            "backend": "faster_whisper", "languages": ["bn"], "local_dir": "bn-a",
        }],
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    manager = ModelManager(registry, BackendRegistry(discover_plugins=False))

    with pytest.raises(ModelManagerError, match="compute_type"):
        manager.add_model({
            "id": "bad-ct", "display_name": "Bad", "repo_id": "org/repo",
            "backend": "faster_whisper", "languages": ["bn"], "compute_type": "float16",
        })

    def fake_tf_snapshot(**kwargs):
        staging = Path(kwargs["local_dir"])
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "config.json").write_text("{}", encoding="utf-8")
        (staging / "model.safetensors").write_bytes(b"weights")
        (staging / "preprocessor_config.json").write_text("{}", encoding="utf-8")
        return str(staging)

    monkeypatch.setattr(manager_module, "snapshot_download", fake_tf_snapshot)
    with pytest.raises(InvalidModelFormatError, match="Transformers checkpoint"):
        manager.prepare_model("bn-a")


def test_manager_rollback_fault_injection_preserves_both_models_across_all_stages(tmp_path, monkeypatch):
    import pytest
    from core.model_manager import ModelManagerError
    from core.model_registry import ModelRegistryError

    def setup_pair(subdir_name: str):
        model_root = tmp_path / subdir_name / "models"
        monkeypatch.setattr(config, "MODEL_DIR", model_root)
        active = model_root / "bn-a"
        previous = model_root / "bn-a.previous"
        active.mkdir(parents=True)
        previous.mkdir(parents=True)
        (active / "fake.model").write_bytes(b"active-new")
        (previous / "fake.model").write_bytes(b"previous-old")
        (active / ".btp-model.json").write_text(json.dumps({
            "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "new", "compute_type": "int8"
        }), encoding="utf-8")
        (previous / ".btp-model.json").write_text(json.dumps({
            "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "old", "compute_type": "int8"
        }), encoding="utf-8")

        catalog = tmp_path / subdir_name / "catalog.json"
        catalog.write_text(json.dumps({
            "schema_version": 1,
            "default_models": {"bn": "bn-a"},
            "models": [{
                "id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "new",
                "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"
            }],
        }), encoding="utf-8")
        registry = ModelRegistry(catalog, tmp_path / subdir_name / "prefs.json", defaults_path=catalog)
        manager = ModelManager(registry, FakeBackendRegistry(FakeBackend()))
        return active, previous, active.with_name("bn-a.rollback-tmp"), registry, manager

    def assert_intact(active: Path, previous: Path, rollback_tmp: Path, registry: ModelRegistry):
        assert active.is_dir()
        assert previous.is_dir()
        assert not rollback_tmp.exists()
        assert (active / "fake.model").read_bytes() == b"active-new"
        assert (previous / "fake.model").read_bytes() == b"previous-old"
        assert json.loads((active / ".btp-model.json").read_text(encoding="utf-8"))["revision"] == "new"
        assert json.loads((previous / ".btp-model.json").read_text(encoding="utf-8"))["revision"] == "old"
        assert registry.get("bn-a").revision == "new"

    # Stage 1 failure: target -> rollback-tmp
    active, previous, rtmp, registry, manager = setup_pair("stage1")
    orig_replace = Path.replace

    def fail_stage1(self, target):
        if self == active and target == rtmp:
            raise OSError("injected stage 1 failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_stage1)
    with pytest.raises(ModelManagerError, match="injected stage 1 failure"):
        manager.rollback_model("bn-a")
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert_intact(active, previous, rtmp, registry)

    # Stage 2 failure: backup -> target
    active, previous, rtmp, registry, manager = setup_pair("stage2")

    def fail_stage2(self, target):
        if self == previous and target == active:
            raise OSError("injected stage 2 failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_stage2)
    with pytest.raises(ModelManagerError, match="injected stage 2 failure"):
        manager.rollback_model("bn-a")
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert_intact(active, previous, rtmp, registry)

    # Stage 3 failure: rollback-tmp -> backup
    active, previous, rtmp, registry, manager = setup_pair("stage3")

    def fail_stage3(self, target):
        if self == rtmp and target == previous:
            raise OSError("injected stage 3 failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_stage3)
    with pytest.raises(ModelManagerError, match="injected stage 3 failure"):
        manager.rollback_model("bn-a")
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert_intact(active, previous, rtmp, registry)

    # Stage 4 failure: registry.update_model fails after directory swap
    active, previous, rtmp, registry, manager = setup_pair("stage4")
    monkeypatch.setattr(
        registry,
        "update_model",
        lambda *_a, **_kw: (_ for _ in ()).throw(ModelRegistryError("injected registry update failure")),
    )
    with pytest.raises(ModelManagerError, match="injected registry update failure"):
        manager.rollback_model("bn-a")
    assert_intact(active, previous, rtmp, registry)

    # Stage 5: the catalog is atomically updated, then an exception is raised.
    # The rollback transaction must restore both the model directories and the
    # exact pre-transaction catalog metadata.
    active, previous, rtmp, registry, manager = setup_pair("stage5")
    original_update = registry.update_model

    def update_catalog_then_fail(*args, **kwargs):
        original_update(*args, **kwargs)
        raise ModelRegistryError("injected post-write registry failure")

    monkeypatch.setattr(registry, "update_model", update_catalog_then_fail)
    with pytest.raises(ModelManagerError, match="injected post-write registry failure"):
        manager.rollback_model("bn-a")
    assert_intact(active, previous, rtmp, registry)


def test_manager_never_deletes_interrupted_rollback_directory(tmp_path, monkeypatch):
    import pytest
    from core.model_manager import ModelManagerError

    model_root = tmp_path / "models"
    monkeypatch.setattr(config, "MODEL_DIR", model_root)
    active = model_root / "bn-a"
    previous = model_root / "bn-a.previous"
    interrupted = model_root / "bn-a.rollback-tmp"
    active.mkdir(parents=True)
    previous.mkdir(parents=True)
    interrupted.mkdir(parents=True)
    (active / "fake.model").write_bytes(b"active-new")
    (previous / "fake.model").write_bytes(b"previous-old")
    (interrupted / "recovery-only.bin").write_bytes(b"preserve-me")
    (active / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "new", "compute_type": "int8"
    }), encoding="utf-8")
    (previous / ".btp-model.json").write_text(json.dumps({
        "model_id": "bn-a", "backend": "fake", "repo_id": "org/model", "revision": "old", "compute_type": "int8"
    }), encoding="utf-8")

    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "schema_version": 1,
        "default_models": {"bn": "bn-a"},
        "models": [{
            "id": "bn-a", "display_name": "A", "repo_id": "org/model", "revision": "new",
            "backend": "fake", "languages": ["bn"], "local_dir": "bn-a"
        }],
    }), encoding="utf-8")
    registry = ModelRegistry(catalog, tmp_path / "prefs.json", defaults_path=catalog)
    manager = ModelManager(registry, FakeBackendRegistry(FakeBackend()))

    with pytest.raises(ModelManagerError, match="interrupted rollback directory exists"):
        manager.rollback_model("bn-a")

    assert (active / "fake.model").read_bytes() == b"active-new"
    assert (previous / "fake.model").read_bytes() == b"previous-old"
    assert (interrupted / "recovery-only.bin").read_bytes() == b"preserve-me"


