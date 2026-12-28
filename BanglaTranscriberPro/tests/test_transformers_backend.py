"""Tests for the Transformers ASR backend and model compatibility."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import os
import pytest

from core.backends.transformers_asr_backend import TransformersASRBackend


# ---------------------------------------------------------------------------
# 1-14. Transformers backend tests
# ---------------------------------------------------------------------------


def test_valid_transformers_model_validation(tmp_path):
    """1. A valid supported Transformers ASR model is accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_missing_config_rejected(tmp_path):
    """2. Missing config.json is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_missing_model_weights_rejected(tmp_path):
    """3. Missing model weights are rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_missing_processor_files_rejected(tmp_path):
    """4. Missing processor/tokenizer configuration is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert not backend.validate_model(tmp_path, spec)


def test_missing_checkpoint_shard_rejected(tmp_path):
    """5. Missing referenced checkpoint shard files are rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin"}}', encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    # Referenced shard shard1.bin does not exist
    assert not backend.validate_model(tmp_path, spec)


def test_correct_pipeline_initialization_options(tmp_path, monkeypatch):
    """6. Pipeline initialization options are consumed during load, not inference."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "pipeline_options": {"chunk_length_s": 30, "stride_length_s": (5, 5)},
            "language_map": {"bn": "bengali", "en": "english"},
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakePipeline:
        def __init__(self, pipeline_options=None, **kwargs):
            captured["init_pipeline_options"] = pipeline_options

        def __call__(self, *args, **kwargs):
            captured["call_kwargs"] = kwargs
            return {"chunks": [{"timestamp": (0.0, 1.0), "text": "hello"}]}

    fake_model = FakePipeline(
        pipeline_options=spec.backend_options.get("pipeline_options", {})
    )
    assert captured["init_pipeline_options"] == {"chunk_length_s": 30, "stride_length_s": (5, 5)}
    # Now test transcribe: pipeline_options must NOT leak into call kwargs
    captured["call_kwargs"] = {}
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn"))
    assert "chunk_length_s" not in captured.get("call_kwargs", {})
    assert "stride_length_s" not in captured.get("call_kwargs", {})


def test_no_faster_whisper_option_leakage(tmp_path, monkeypatch):
    """7. Faster-Whisper options (vad_filter, vad_parameters) are not forwarded."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 500},
            "language_map": {"bn": "bengali", "en": "english"},
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakePipeline:
        def __init__(self, pipeline_options=None, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            captured["call_kwargs"] = kwargs
            return {"chunks": []}

    fake_model = FakePipeline()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn"))
    call_kwargs = captured.get("call_kwargs", {})
    assert "vad_filter" not in call_kwargs
    assert "vad_parameters" not in call_kwargs


def test_no_pipeline_option_leakage_during_inference(tmp_path, monkeypatch):
    """8. Pipeline initialization options are not forwarded during inference."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "pipeline_options": {"chunk_length_s": 30, "stride_length_s": (5, 5)},
            "language_map": {"bn": "bengali", "en": "english"},
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakePipeline:
        def __init__(self, pipeline_options=None, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            captured["call_kwargs"] = kwargs
            return {"chunks": []}

    fake_model = FakePipeline(
        pipeline_options=spec.backend_options.get("pipeline_options", {})
    )
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn"))
    call_kwargs = captured.get("call_kwargs", {})
    assert "chunk_length_s" not in call_kwargs
    assert "stride_length_s" not in call_kwargs


def test_correct_generate_kwargs_handling(tmp_path, monkeypatch):
    """9. generate_kwargs from backend_options are used during inference."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "generate_kwargs": {"num_beams": 3, "task": "transcribe"},
            "language_map": {"bn": "bengali", "en": "english"},
            "use_whisper_generation": True,
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", beam_size=5))
    assert "generate_kwargs" in captured
    gkw = captured["generate_kwargs"]
    assert gkw["num_beams"] == 5  # beam_size overrides
    assert gkw["task"] == "transcribe"
    assert gkw["language"] == "bengali"


def test_correct_bengali_language_mapping(tmp_path, monkeypatch):
    """10. Bengali language is mapped correctly."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "language_map": {"bn": "bengali", "en": "english"},
            "use_whisper_generation": True,
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn"))
    gkw = captured.get("generate_kwargs", {})
    assert gkw.get("language") == "bengali"


def test_correct_english_language_mapping(tmp_path, monkeypatch):
    """11. English language is mapped correctly."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "language_map": {"bn": "bengali", "en": "english"},
            "use_whisper_generation": True,
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="en"))
    gkw = captured.get("generate_kwargs", {})
    assert gkw.get("language") == "english"


def test_timestamp_normalization(tmp_path, monkeypatch):
    """12. Timestamps are normalized (negative starts clamped, end >= start)."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {
                "chunks": [
                    {"timestamp": (-0.5, 0.5), "text": "  বাংলা  "},
                    {"timestamp": (1.0, None), "text": "second"},
                    {"timestamp": (None, None), "text": "third"},
                ]
            }

    fake_model = FakeModel()
    segs, _ = backend.transcribe(fake_model, "clip.wav", spec, language="bn")
    seg_list = list(segs)
    assert seg_list[0].start == 0.0  # negative clamped
    assert seg_list[0].end == 0.5
    assert seg_list[1].start == 1.0
    assert seg_list[1].end == 1.0  # None end falls back to start
    assert seg_list[2].start == 0.0
    assert seg_list[2].end == 0.0  # both None -> (0,0)


def test_empty_output_handling(tmp_path, monkeypatch):
    """13. Empty transcription output is handled gracefully."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    segs, info = backend.transcribe(fake_model, "clip.wav", spec, language="bn")
    assert list(segs) == []
    assert info.language == "bn"


def test_backend_exception_normalization(tmp_path, monkeypatch):
    """14. Backend exceptions are normalized consistently."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    fake_model = FakeModel()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        list(backend.transcribe(fake_model, "clip.wav", spec, language="bn"))


# ---------------------------------------------------------------------------
# Model compatibility tests (CTranslate2 vs Transformers)
# ---------------------------------------------------------------------------


def test_valid_ct2_model_accepted_by_faster_whisper(tmp_path):
    """Valid CTranslate2 model is accepted by faster_whisper."""
    from core.backends.faster_whisper_backend import FasterWhisperBackend

    backend = FasterWhisperBackend()
    spec = SimpleNamespace()
    for filename in backend.REQUIRED_FILES:
        (tmp_path / filename).write_bytes(b"fixture" if filename != "model.bin" else b"weights")
    assert backend.validate_model(tmp_path, spec)


def test_valid_transformers_model_accepted(tmp_path):
    """A valid supported Transformers ASR model is accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_transformers_checkpoint_rejected_by_ct2(tmp_path):
    """A Transformers checkpoint is rejected by CTranslate2."""
    from core.backends.faster_whisper_backend import FasterWhisperBackend

    backend = FasterWhisperBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_ct2_checkpoint_rejected_by_transformers(tmp_path):
    """A CTranslate2-only checkpoint is rejected by Transformers."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.bin").write_bytes(b"ct2-weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_incomplete_repository_rejected(tmp_path):
    """An incomplete repository is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_invalid_sharded_checkpoint_references_rejected(tmp_path):
    """Invalid sharded checkpoint index references are rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "nonexistent.bin"}}', encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_actionable_compatibility_errors(tmp_path):
    """Invalid or unsupported model architecture produces an understandable error."""
    from core.backends.faster_whisper_backend import FasterWhisperBackend

    fw_backend = FasterWhisperBackend()
    tf_backend = TransformersASRBackend()
    spec = SimpleNamespace()

    # TF-only checkpoint registered as faster_whisper -> rejected with clear error
    tf_dir = tmp_path / "tf-only"
    tf_dir.mkdir()
    (tf_dir / "config.json").write_text("{}", encoding="utf-8")
    (tf_dir / "model.safetensors").write_bytes(b"weights")
    (tf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tf_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not fw_backend.validate_model(tf_dir, spec)

    # CT2-only checkpoint registered as transformers_asr -> rejected with clear error
    ct2_dir = tmp_path / "ct2-only"
    ct2_dir.mkdir()
    (ct2_dir / "config.json").write_text("{}", encoding="utf-8")
    (ct2_dir / "model.bin").write_bytes(b"ct2-weights")
    (ct2_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not tf_backend.validate_model(ct2_dir, spec)


# ---------------------------------------------------------------------------
# 15-22. Enhanced sharded checkpoint validation
# ---------------------------------------------------------------------------


def test_valid_sharded_model_accepted(tmp_path):
    """Valid sharded model with all referenced shards is accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin", "layer.1.weight": "shard2.bin"}}',
        encoding="utf-8",
    )
    (tmp_path / "shard1.bin").write_bytes(b"weights1")
    (tmp_path / "shard2.bin").write_bytes(b"weights2")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_missing_shard_rejected(tmp_path):
    """One missing shard invalidates the repository."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin", "layer.1.weight": "shard2.bin"}}',
        encoding="utf-8",
    )
    (tmp_path / "shard1.bin").write_bytes(b"weights")
    # shard2.bin is referenced but missing
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_empty_shard_index_rejected(tmp_path):
    """Empty weight_map invalidates the repository."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_missing_weight_map_rejected(tmp_path):
    """Missing weight_map in shard index invalidates the repository."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text('{}', encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_malformed_index_json_rejected(tmp_path):
    """Malformed JSON in shard index invalidates the repository."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_absolute_shard_path_rejected(tmp_path):
    """Absolute shard path in weight_map is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "/etc/passwd"}}', encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_path_traversal_shard_rejected(tmp_path):
    """Path traversal (../) in weight_map is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "../escape.bin"}}', encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_symlink_parent_directory_escape_rejected(tmp_path):
    """Symlink escape in parent directory of a shard is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "subdir/shard1.bin"}}',
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    # Create a target directory OUTSIDE the model root
    import tempfile
    outside = Path(tempfile.mkdtemp())
    (outside / "shard1.bin").write_bytes(b"weights")
    # Create subdir as a symlink pointing outside model_dir
    subdir = tmp_path / "subdir"
    os.symlink(outside, subdir)
    assert not backend.validate_model(tmp_path, spec)


def test_symlink_file_escape_rejected(tmp_path):
    """Symlink escape in shard file itself is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin"}}', encoding="utf-8"
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    # Create symlink target OUTSIDE the model root
    import tempfile
    outside = Path(tempfile.mkdtemp())
    (outside / "shard1.bin").write_bytes(b"weights")
    os.symlink(outside / "shard1.bin", tmp_path / "shard1.bin")
    assert not backend.validate_model(tmp_path, spec)


def test_resolved_shard_stays_inside_model_root(tmp_path):
    """Valid shards with resolved paths inside model root are accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin"}}',
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "shard1.bin").write_bytes(b"valid weights")
    assert backend.validate_model(tmp_path, spec)


def test_architecture_and_model_type_consistency(tmp_path):
    """Architecture check and model_type check are consistent."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()

    # architectures listed + supported model_type → accepted
    (tmp_path / "config.json").write_text(
        '{"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}',
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)

    # architectures listed + unsupported model_type → rejected (architecture wins)
    (tmp_path2 := tmp_path / "sub")
    tmp_path2.mkdir()
    (tmp_path2 / "config.json").write_text(
        '{"architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox"}',
        encoding="utf-8",
    )
    (tmp_path2 / "model.safetensors").write_bytes(b"weights")
    (tmp_path2 / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path2, spec)


def test_unknown_architecture_not_silently_accepted(tmp_path):
    """Unknown architecture (not in SUPPORTED_ARCHITECTURES) is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text(
        '{"architectures": ["UnknownArchitecture"]}', encoding="utf-8"
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_no_architecture_no_model_type_rejected(tmp_path):
    """When neither architectures nor model_type is specified, model is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_empty_shard_file_rejected(tmp_path):
    """Empty referenced shard file invalidates the repository."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        '{"weight_map": {"layer.0.weight": "shard1.bin"}}', encoding="utf-8"
    )
    (tmp_path / "shard1.bin").write_bytes(b"")  # empty file
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


# ---------------------------------------------------------------------------
# 23-28. Model architecture validation
# ---------------------------------------------------------------------------


def test_unsupported_architecture_rejected(tmp_path):
    """Unsupported model architecture in config.json is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text(
        '{"architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox"}',
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_supported_architecture_accepted(tmp_path):
    """Supported architecture (WhisperForConditionalGeneration) is accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text(
        '{"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}',
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_no_architectures_known_model_type_accepted(tmp_path):
    """Known model_type without architectures list is accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_no_architectures_unknown_model_type_rejected(tmp_path):
    """Unknown model_type without architectures list is rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "gpt_neox"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_multiple_architectures_mixed_rejected(tmp_path):
    """Mixed supported + unsupported architecture entries are rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text(
        '{"architectures": ["GPTNeoXForCausalLM", "WhisperForConditionalGeneration"]}',
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


# ---------------------------------------------------------------------------
# 29-36. Inference overrides handling
# ---------------------------------------------------------------------------


def test_valid_inference_override_applied(tmp_path):
    """Allowed inference override keys are applied during transcribe."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", return_timestamps=False))
    assert captured.get("return_timestamps") is False


def test_unknown_inference_override_rejected(tmp_path):
    """Unknown inference override keys raise ValueError."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )
    fake_model = SimpleNamespace()
    with pytest.raises(ValueError, match="Unsupported inference override keys"):
        list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", invalid_key="value"))


def test_pipeline_options_not_leaking_via_override(tmp_path):
    """pipeline_options cannot be injected via overrides."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "language_map": {"bn": "bengali", "en": "english"},
            "pipeline_options": {"chunk_length_s": 30},
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    # Attempting to override pipeline_options via **overrides should be rejected
    with pytest.raises(ValueError):
        list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", pipeline_options={"chunk_length_s": 60}))
    assert "chunk_length_s" not in captured


def test_fw_only_keys_not_leaking_via_override(tmp_path):
    """Faster-Whisper-only keys cannot be injected via overrides."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={"language_map": {"bn": "bengali", "en": "english"}},
        task="transcribe",
        initial_prompt="",
    )
    fake_model = SimpleNamespace()
    with pytest.raises(ValueError, match="Unsupported inference override keys"):
        list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", vad_filter=True))


def test_beam_size_precedence_over_generate_kwargs(tmp_path):
    """beam_size takes precedence over generate_kwargs['num_beams']."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={
            "generate_kwargs": {"num_beams": 3, "task": "transcribe"},
            "language_map": {"bn": "bengali", "en": "english"},
            "use_whisper_generation": True,
        },
        task="transcribe",
        initial_prompt="",
    )
    captured = {}

    class FakeModel:
        config = SimpleNamespace(model_type="whisper")
        tokenizer = None

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return {"chunks": []}

    fake_model = FakeModel()
    list(backend.transcribe(fake_model, "clip.wav", spec, language="bn", beam_size=9))
    gkw = captured.get("generate_kwargs", {})
    assert gkw["num_beams"] == 9  # beam_size overrides generate_kwargs default


# ---------------------------------------------------------------------------
# 37-43. Real load_model() execution with mocked dependencies
# ---------------------------------------------------------------------------


def test_load_model_passes_local_files_only(tmp_path, monkeypatch):
    """load_model() enforces local_files_only=True in model_kwargs."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="float32",
    )
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    captured = {}

    class FakeProcessor:
        tokenizer = None
        feature_extractor = None

    class FakePipeline:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None, bfloat16="bf16", float32="f32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kw: FakeProcessor()),
        pipeline=FakePipeline,
    ))

    model = backend.load_model(tmp_path, spec)
    assert captured["model_kwargs"]["local_files_only"] is True
    assert captured["task"] == "automatic-speech-recognition"
    assert captured["device"] == -1


def test_load_model_passes_processor_objects(tmp_path, monkeypatch):
    """load_model() passes processor tokenizer and feature_extractor to pipeline."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="float32",
    )
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    captured = {}

    fake_tokenizer = object()
    fake_feature_extractor = object()

    class FakeProcessor:
        tokenizer = fake_tokenizer
        feature_extractor = fake_feature_extractor

    class FakePipeline:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None, bfloat16="bf16", float32="f32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kw: FakeProcessor()),
        pipeline=FakePipeline,
    ))

    backend.load_model(tmp_path, spec)
    assert captured["tokenizer"] is fake_tokenizer
    assert captured["feature_extractor"] is fake_feature_extractor


def test_load_model_passes_cpu_device(tmp_path, monkeypatch):
    """load_model() passes device=-1 (CPU) to pipeline."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="float32",
    )
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    captured = {}

    class FakeProcessor:
        tokenizer = None
        feature_extractor = None

    class FakePipeline:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None, bfloat16="bf16", float32="f32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kw: FakeProcessor()),
        pipeline=FakePipeline,
    ))

    backend.load_model(tmp_path, spec)
    assert captured["device"] == -1


def test_load_model_passes_compute_type_precision(tmp_path, monkeypatch):
    """load_model() sets torch_dtype based on compute_type."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="bfloat16",
    )
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    captured = {}

    class FakeProcessor:
        tokenizer = None
        feature_extractor = None

    class FakePipeline:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import sys
    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(set_num_threads=lambda n: None, bfloat16="BF16_DTYPE", float32="F32_DTYPE"),
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kw: FakeProcessor()),
        pipeline=FakePipeline,
    ))

    backend.load_model(tmp_path, spec)
    assert captured["model_kwargs"]["torch_dtype"] == "BF16_DTYPE"


def test_load_model_import_error(tmp_path, monkeypatch):
    """Missing transformers dependency produces clear error."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="float32",
    )

    # Mock torch as available but transformers as missing
    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises((RuntimeError, ImportError), match="transformers|Transformers"):
        backend.load_model(tmp_path, spec)


def test_load_model_pipeline_creation_error(tmp_path, monkeypatch):
    """Pipeline creation errors are normalized to RuntimeError."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace(
        backend_options={},
        task="transcribe",
        initial_prompt="",
        cpu_threads=2,
        compute_type="float32",
    )
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    class FakeProcessor:
        tokenizer = None
        feature_extractor = None

    def fake_pipeline(*args, **kwargs):
        raise RuntimeError("CUDA out of memory during pipeline creation")

    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None, bfloat16="bf16", float32="f32"))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kw: FakeProcessor()),
        pipeline=fake_pipeline,
    ))

    with pytest.raises(RuntimeError, match="Transformers could not load this local ASR model"):
        backend.load_model(tmp_path, spec)


# ---------------------------------------------------------------------------
# 44-55. Strict architecture validation tests
# ---------------------------------------------------------------------------


def _write_transformers_model(tmp_path, architectures=None, model_type=None,
                              weights_file="model.safetensors", processor="{}"):
    """Helper to write a minimal Transformers model config."""
    import json
    config = {}
    if architectures is not None:
        config["architectures"] = architectures
    if model_type is not None:
        config["model_type"] = model_type
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / weights_file).write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text(processor, encoding="utf-8")


def test_supported_architecture_whisper_accepted(tmp_path):
    """1. WhisperForConditionalGeneration with model_type=whisper accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["WhisperForConditionalGeneration"],
        model_type="whisper",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_distilwhisper_accepted(tmp_path):
    """2. DistilWhisperForConditionalGeneration with model_type=whisper accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["DistilWhisperForConditionalGeneration"],
        model_type="whisper",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_wav2vec2_accepted(tmp_path):
    """3. Wav2Vec2ForCTC with model_type=wav2vec2 accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["Wav2Vec2ForCTC"],
        model_type="wav2vec2",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_hubert_accepted(tmp_path):
    """4. HubertForCTC with model_type=hubert accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["HubertForCTC"],
        model_type="hubert",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_sew_accepted(tmp_path):
    """5. SEWForCTC with model_type=sew accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["SEWForCTC"],
        model_type="sew",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_sewdt_accepted(tmp_path):
    """6. SEWDTForCTC with model_type=sew accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["SEWDTForCTC"],
        model_type="sew",
    )
    assert backend.validate_model(tmp_path, spec)


def test_supported_model_type_without_architectures_whisper(tmp_path):
    """7. model_type=whisper without architectures accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=None, model_type="whisper")
    assert backend.validate_model(tmp_path, spec)


def test_supported_model_type_without_architectures_wav2vec2(tmp_path):
    """8. model_type=wav2vec2 without architectures accepted."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=None, model_type="wav2vec2")
    assert backend.validate_model(tmp_path, spec)


def test_supported_architecture_incompatible_model_type_rejected(tmp_path):
    """9. WhisperForConditionalGeneration + model_type=gpt_neox rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["WhisperForConditionalGeneration"],
        model_type="gpt_neox",
    )
    assert not backend.validate_model(tmp_path, spec)


def test_unsupported_architecture_supported_model_type_rejected(tmp_path):
    """10. GPTNeoXForCausalLM + model_type=whisper rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(
        tmp_path,
        architectures=["GPTNeoXForCausalLM"],
        model_type="whisper",
    )
    assert not backend.validate_model(tmp_path, spec)


def test_non_asr_model_type_without_architecture_rejected(tmp_path):
    """11. model_type=bart without architectures rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=None, model_type="bart")
    assert not backend.validate_model(tmp_path, spec)


def test_both_architecture_and_model_type_missing_rejected(tmp_path):
    """12. No architectures and no model_type → rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=None, model_type=None)
    assert not backend.validate_model(tmp_path, spec)


def test_empty_architecture_list_with_no_model_type_rejected(tmp_path):
    """Empty architecture list with no model_type → rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=[], model_type=None)
    assert not backend.validate_model(tmp_path, spec)


def test_architecture_wrong_data_type_rejected(tmp_path):
    """Architecture value with wrong data type (not a string) → rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    import json
    config = {"architectures": [123], "model_type": "whisper"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_architecture_list_non_string_entries_rejected(tmp_path):
    """Architecture list containing non-string values → rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    import json
    config = {"architectures": ["WhisperForConditionalGeneration", None], "model_type": "whisper"}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_unknown_model_type_rejected(tmp_path):
    """Unknown model_type without architectures → rejected."""
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    _write_transformers_model(tmp_path, architectures=None, model_type="unknown_type_xyz")
    assert not backend.validate_model(tmp_path, spec)
