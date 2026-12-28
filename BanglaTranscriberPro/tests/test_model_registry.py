import json
from pathlib import Path

import pytest

import config
from core.model_registry import ModelRegistry, ModelRegistryError


def write_catalog(path: Path, models, defaults):
    path.write_text(
        json.dumps({"schema_version": 1, "default_models": defaults, "models": models}),
        encoding="utf-8",
    )


def model(model_id, local_dir, languages=("bn",), backend="faster_whisper", repo_id=None):
    return {
        "id": model_id,
        "display_name": model_id,
        "repo_id": repo_id,
        "backend": backend,
        "languages": list(languages),
        "local_dir": local_dir,
        "compute_type": "int8",
    }


def test_registry_reads_catalog_and_language_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    catalog = tmp_path / "catalog.json"
    prefs = tmp_path / "preferences.json"
    write_catalog(catalog, [model("bn-a", "bn-a"), model("en-a", "en-a", ("en",))], {"bn": "bn-a", "en": "en-a"})
    registry = ModelRegistry(catalog, prefs, defaults_path=catalog)
    assert registry.get_for_language("বাংলা").id == "bn-a"
    assert registry.get_for_language("English").id == "en-a"
    assert registry.get("bn-a").model_dir == (tmp_path / "models" / "bn-a")


def test_registry_persists_selected_model(tmp_path):
    catalog = tmp_path / "catalog.json"
    prefs = tmp_path / "preferences.json"
    write_catalog(catalog, [model("bn-a", "bn-a"), model("bn-b", "bn-b")], {"bn": "bn-a"})
    registry = ModelRegistry(catalog, prefs, defaults_path=catalog)
    registry.set_default_model("bn", "bn-b")
    assert registry.get_default_model_id("bn") == "bn-b"


def test_registry_adds_model_without_code_change(tmp_path):
    catalog = tmp_path / "catalog.json"
    write_catalog(catalog, [model("bn-a", "bn-a")], {"bn": "bn-a"})
    registry = ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)
    added = registry.add_model(model("bn-new", "bn-new", repo_id="org/new-ct2-model"))
    assert added.id == "bn-new"
    assert registry.get("bn-new").repo_id == "org/new-ct2-model"


def test_registry_rejects_path_traversal(tmp_path):
    catalog = tmp_path / "catalog.json"
    write_catalog(catalog, [model("bad", "../outside")], {"bn": "bad"})
    with pytest.raises(ModelRegistryError, match="Unsafe local_dir"):
        ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)


def test_registry_rejects_model_for_wrong_language(tmp_path):
    catalog = tmp_path / "catalog.json"
    write_catalog(catalog, [model("en-a", "en-a", ("en",))], {"bn": "en-a"})
    with pytest.raises(ModelRegistryError, match="invalid for language"):
        ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)


def test_registry_rejects_gpu_model_definition(tmp_path):
    catalog = tmp_path / "catalog.json"
    gpu_model = model("gpu", "gpu")
    gpu_model["device"] = "cuda"
    write_catalog(catalog, [gpu_model], {"bn": "gpu"})
    with pytest.raises(ModelRegistryError, match="CPU-only"):
        ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)


def test_registry_rejects_dot_local_dir_and_malformed_fields(tmp_path):
    catalog = tmp_path / "catalog.json"
    write_catalog(catalog, [model("dot", ".")], {"bn": "dot"})
    with pytest.raises(ModelRegistryError, match="Unsafe local_dir"):
        ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)

    bad_threads = model("bad-threads", "bad-threads")
    bad_threads["cpu_threads"] = True
    write_catalog(catalog, [bad_threads], {"bn": "bad-threads"})
    with pytest.raises(ModelRegistryError, match="cpu_threads"):
        ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)


def test_registry_defaults_compute_type_accurately_per_backend(tmp_path):
    catalog = tmp_path / "catalog.json"
    fw = {"id": "fw-default", "display_name": "FW", "repo_id": None, "backend": "faster_whisper", "languages": ["bn"], "local_dir": "fw-default"}
    tf = {"id": "tf-default", "display_name": "TF", "repo_id": None, "backend": "transformers_asr", "languages": ["bn"], "local_dir": "tf-default"}
    write_catalog(catalog, [fw, tf], {"bn": "fw-default"})
    registry = ModelRegistry(catalog, tmp_path / "preferences.json", defaults_path=catalog)
    assert registry.get("fw-default").compute_type == "int8"
    assert registry.get("tf-default").compute_type == "float32"


