from pathlib import Path
from types import SimpleNamespace

import pytest

from core.backends.base_backend import BackendSegment
from core.backends.faster_whisper_backend import FasterWhisperBackend
from core.backends.transformers_asr_backend import TransformersASRBackend


def test_faster_whisper_backend_requires_local_ct2_assets(tmp_path):
    backend = FasterWhisperBackend()
    spec = SimpleNamespace()
    assert not backend.validate_model(tmp_path, spec)
    for filename in backend.REQUIRED_FILES:
        (tmp_path / filename).write_bytes(b"fixture")
    assert backend.validate_model(tmp_path, spec)


def test_faster_whisper_rejects_empty_model_bin_and_transformers_checkpoint(tmp_path):
    backend = FasterWhisperBackend()
    spec = SimpleNamespace()
    for filename in backend.REQUIRED_FILES:
        (tmp_path / filename).write_bytes(b"" if filename == "model.bin" else b"{}")
    assert not backend.validate_model(tmp_path, spec)

    tf_dir = tmp_path / "tf"
    tf_dir.mkdir()
    (tf_dir / "config.json").write_text("{}", encoding="utf-8")
    (tf_dir / "model.safetensors").write_bytes(b"weights")
    (tf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tf_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tf_dir, spec)


def test_transformers_backend_requires_config_weights_and_processor(tmp_path):
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    assert not backend.validate_model(tmp_path, spec)
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert backend.validate_model(tmp_path, spec)


def test_transformers_backend_rejects_ct2_only_dir(tmp_path):
    backend = TransformersASRBackend()
    spec = SimpleNamespace()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.bin").write_bytes(b"ct2-weights")
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    assert not backend.validate_model(tmp_path, spec)


def test_backend_validate_spec_checks_device_compute_type_and_task():
    fw = FasterWhisperBackend()
    fw.validate_spec(SimpleNamespace(device="cpu", compute_type="int8", task="transcribe"))
    with pytest.raises(ValueError, match="compute_type"):
        fw.validate_spec(SimpleNamespace(device="cpu", compute_type="float16", task="transcribe"))
    with pytest.raises(ValueError, match="CPU only"):
        fw.validate_spec(SimpleNamespace(device="cuda", compute_type="int8", task="transcribe"))

    tf = TransformersASRBackend()
    tf.validate_spec(SimpleNamespace(device="cpu", compute_type="float32", task="transcribe"))
    with pytest.raises(ValueError, match="does not support CPU INT8"):
        tf.validate_spec(SimpleNamespace(device="cpu", compute_type="int8", task="transcribe"))
    with pytest.raises(ValueError, match="compute_type"):
        tf.validate_spec(SimpleNamespace(device="cpu", compute_type="fp8", task="transcribe"))


def test_backends_normalize_segments_to_backend_segment():
    fw = FasterWhisperBackend()
    fake_fw_model = SimpleNamespace(
        transcribe=lambda *a, **kw: (
            iter([SimpleNamespace(start=-0.5, end=-0.1, text="  বাংলা  ")]),
            SimpleNamespace(language="bn", language_probability=0.95),
        )
    )
    fw_spec = SimpleNamespace(task="transcribe", initial_prompt="", backend_options={})
    segs, info = fw.transcribe(fake_fw_model, "clip.wav", fw_spec, language="bn")
    seg_list = list(segs)
    assert seg_list == [BackendSegment(start=0.0, end=0.0, text="বাংলা")]
    assert info.language == "bn"

    tf = TransformersASRBackend()
    fake_tf_model = lambda *a, **kw: {"chunks": [{"timestamp": (1.0, 0.5), "text": "  hello  "}]}
    tf_spec = SimpleNamespace(task="transcribe", initial_prompt="", backend_options={})
    tf_segs, tf_info = tf.transcribe(fake_tf_model, "clip.wav", tf_spec, language="en")
    assert list(tf_segs) == [BackendSegment(start=1.0, end=1.0, text="hello")]
    assert tf_info.language == "en"

