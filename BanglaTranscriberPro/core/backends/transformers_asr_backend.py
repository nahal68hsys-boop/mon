"""Optional Hugging Face Transformers ASR adapter.

This backend targets Transformers models supported by the
"automatic-speech-recognition" pipeline. It is optional because PyTorch is a
large dependency and can be a poor fit for some 8 GB CPU-only laptops.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.backends.base_backend import BaseASRBackend, BackendInfo, BackendSegment


class TransformersASRBackend(BaseASRBackend):
    backend_id = "transformers_asr"
    SUPPORTED_CPU_COMPUTE_TYPES = ("float32", "bfloat16", "auto", "default")
    SUPPORTED_TASKS = ("transcribe", "translate")

    WEIGHT_MARKERS = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    PROCESSOR_MARKERS = (
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )

    # Transformers model architectures known to work with the automatic-speech-recognition pipeline.
    # Only ASR-capable architectures are included; generic text-generation
    # architectures (Bart, T5, M2M100, etc.) are deliberately excluded because
    # they are not verified for speech-to-text pipeline compatibility.
    SUPPORTED_ARCHITECTURES = frozenset({
        "WhisperForConditionalGeneration",
        "DistilWhisperForConditionalGeneration",
        "Wav2Vec2ForCTC",
        "HubertForCTC",
        "SEWForCTC",
        "SEWDTForCTC",
    })

    # Explicit mapping from supported architecture to its expected model_type.
    # This prevents accepting an architecture whose config declares an
    # incompatible model_type family.
    ARCH_TO_MODEL_TYPE = {
        "WhisperForConditionalGeneration": "whisper",
        "DistilWhisperForConditionalGeneration": "whisper",
        "Wav2Vec2ForCTC": "wav2vec2",
        "HubertForCTC": "hubert",
        "SEWForCTC": "sew",
        "SEWDTForCTC": "sew",
    }

    # ASR-compatible model_type values accepted when no architectures list is
    # present. Non-ASR text-generation types (bart, t5, m2m100, gpt_neox,
    # etc.) are deliberately excluded.
    SUPPORTED_MODEL_TYPES = frozenset({"whisper", "wav2vec2", "hubert", "sew"})

    def validate_spec(self, spec: Any) -> None:
        device = str(getattr(spec, "device", "cpu") or "cpu").strip().lower()
        if device != "cpu":
            raise ValueError(f"Backend '{self.backend_id}' supports CPU only, got device '{device}'.")
        compute_type = str(getattr(spec, "compute_type", "float32") or "float32").strip().lower()
        if compute_type == "int8":
            raise ValueError(
                "Backend 'transformers_asr' does not support CPU INT8 quantization "
                "(it cannot run INT8 as FP32). Set compute_type to 'float32' "
                "(or 'bfloat16'/'auto'), or convert the model to CTranslate2 INT8 for 'faster_whisper'."
            )
        if compute_type not in self.SUPPORTED_CPU_COMPUTE_TYPES:
            supported = ", ".join(self.SUPPORTED_CPU_COMPUTE_TYPES)
            raise ValueError(
                f"Unsupported compute_type '{compute_type}' for CPU backend '{self.backend_id}'. "
                f"Supported: {supported}."
            )
        task = str(getattr(spec, "task", "transcribe") or "transcribe").strip().lower()
        if task not in self.SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task '{task}' for backend '{self.backend_id}'.")

    def validate_model(self, model_dir: Path, spec: Any) -> bool:
        del spec
        if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
            return False
        has_weights = any(
            (model_dir / name).is_file() and (model_dir / name).stat().st_size > 0
            for name in self.WEIGHT_MARKERS
        )
        has_processor = any((model_dir / name).is_file() for name in self.PROCESSOR_MARKERS)
        if not has_weights or not has_processor:
            return False
        # Validate model architecture from config.json.
        try:
            import json
            config_data = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            if not isinstance(config_data, dict):
                return False
            architectures = config_data.get("architectures", [])
            model_type = str(config_data.get("model_type", "")).lower()

            # Rule 1 — Architecture list exists: every entry must be valid,
            # non-empty, a known ASR architecture, and consistent with model_type.
            if architectures:
                if not isinstance(architectures, list) or not architectures:
                    return False
                # Every entry must be a non-empty string.
                if not all(isinstance(a, str) and a.strip() for a in architectures):
                    return False
                # Every entry must be a supported ASR architecture; no unknown
                # or non-ASR architectures may appear.
                if not all(a in self.SUPPORTED_ARCHITECTURES for a in architectures):
                    return False
                # All listed architectures must map to a supported model_type.
                expected_types = {
                    self.ARCH_TO_MODEL_TYPE[a] for a in architectures
                }
                # If model_type is also declared, it must match every supported
                # architecture's expected type.
                if model_type:
                    if model_type not in expected_types:
                        return False
                # Rule 4 — Architecture/model_type mismatch: reject when a
                # supported architecture is paired with a contradictory type.
                if len(expected_types) > 1:
                    return False
            # Rule 2 — Model type exists without architecture: accept only an
            # explicitly supported ASR model_type; no permissive defaults.
            elif model_type:
                if model_type not in self.SUPPORTED_MODEL_TYPES:
                    return False
            # Rule 3 — Both architecture and model_type missing: reject.
            else:
                return False
        except (json.JSONDecodeError, OSError, ValueError):
            return False
        # Validate that sharded checkpoint index references point to existing files
        # inside the model directory (no symlink escapes, traversal, or missing shards).
        for index_name in ("pytorch_model.bin.index.json", "model.safetensors.index.json"):
            index_file = model_dir / index_name
            if not index_file.is_file():
                continue
            try:
                index_data = json.loads(index_file.read_text(encoding="utf-8"))
                if not isinstance(index_data, dict):
                    return False
                weight_map = index_data.get("weight_map", {})
                if not isinstance(weight_map, dict) or not weight_map:
                    return False
                model_root = model_dir.resolve()
                for shard_name in weight_map.values():
                    if not isinstance(shard_name, str):
                        return False
                    # Reject absolute paths.
                    if shard_name.startswith("/") or (len(shard_name) > 1 and shard_name[1] == ":"):
                        return False
                    # Reject path traversal in the shard name itself.
                    if ".." in Path(shard_name).parts:
                        return False
                    shard_path = model_dir / shard_name
                    # Resolve the shard path (follows symlinks) and verify it
                    # stays inside the resolved model root.
                    try:
                        resolved_shard = shard_path.resolve()
                    except OSError:
                        return False
                    if not (
                        resolved_shard == model_root
                        or model_root in resolved_shard.parents
                    ):
                        return False
                    # Verify parent directories are not symlink escapes.
                    parent = shard_path.parent
                    try:
                        resolved_parent = parent.resolve()
                    except OSError:
                        return False
                    if not (
                        resolved_parent == model_root
                        or model_root in resolved_parent.parents
                    ):
                        return False
                    # Every referenced shard must exist as a regular file with content.
                    if not resolved_shard.is_file() or resolved_shard.stat().st_size == 0:
                        return False
            except (json.JSONDecodeError, OSError, ValueError):
                return False
        return True

    def load_model(self, model_dir: Path, spec: Any) -> Any:
        self.validate_spec(spec)
        try:
            import torch
            from transformers import AutoProcessor, pipeline
        except ImportError as exc:
            raise RuntimeError(
                "The Transformers backend is optional. Install requirements-transformers.txt "
                "(CPU build) to use this model."
            ) from exc

        # Limit intra-op parallelism to reduce contention and memory spikes on
        # ordinary laptops. The backend remains CPU-only by design.
        torch.set_num_threads(max(1, spec.cpu_threads))
        try:
            processor = AutoProcessor.from_pretrained(
                str(model_dir), local_files_only=True
            )
            pipeline_options = dict(spec.backend_options.get("pipeline_options", {}))
            pipeline_options.setdefault("chunk_length_s", 30)
            pipeline_options.setdefault("stride_length_s", (5, 5))
            model_kwargs = dict(pipeline_options.pop("model_kwargs", {}))
            # The application guarantees local-only inference after download.
            model_kwargs["local_files_only"] = True
            compute_type = str(getattr(spec, "compute_type", "float32") or "float32").strip().lower()
            if compute_type == "bfloat16":
                model_kwargs.setdefault("torch_dtype", torch.bfloat16)
            elif compute_type == "float32":
                model_kwargs.setdefault("torch_dtype", torch.float32)
            processor_args = {}
            if getattr(processor, "tokenizer", None) is not None:
                processor_args["tokenizer"] = processor.tokenizer
            if getattr(processor, "feature_extractor", None) is not None:
                processor_args["feature_extractor"] = processor.feature_extractor
            return self._create_pipeline(
                model_dir, model_kwargs, processor_args, pipeline_options
            )
        except Exception as exc:
            raise RuntimeError(
                f"Transformers could not load this local ASR model: {exc}"
            ) from exc

    def _create_pipeline(self, model_dir, model_kwargs, processor_args, pipeline_options):
        """Create the Transformers pipeline; separable for unit testing."""
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "The Transformers backend requires the transformers package. "
                "Install requirements-transformers.txt (CPU build)."
            ) from exc
        return pipeline(
            task="automatic-speech-recognition",
            model=str(model_dir),
            device=-1,
            model_kwargs=model_kwargs,
            **processor_args,
            **pipeline_options,
        )

    # Faster-Whisper-specific keys that must never be forwarded to the
    # Transformers pipeline __call__ during inference.
    _FW_ONLY_KEYS = frozenset({"vad_filter", "vad_parameters"})

    # Inference-time call options that callers may safely override via **overrides.
    _ALLOWED_OVERRIDE_KEYS = frozenset({
        "return_timestamps",
        "chunk_length_s",
        "stride_length_s",
    })

    def transcribe(
        self,
        model: Any,
        audio_path: str | Path,
        spec: Any,
        *,
        language: str,
        beam_size: int = 5,
        **overrides: Any,
    ):
        options = dict(spec.backend_options)
        # Pipeline-creation options are consumed during load_model(); they must
        # never reach the pipeline __call__ during inference.
        options.pop("pipeline_options", None)
        generate_kwargs = dict(options.pop("generate_kwargs", {}))
        # Faster-Whisper-specific settings must not leak into Transformers.
        for key in self._FW_ONLY_KEYS:
            options.pop(key, None)
        language_map = options.pop("language_map", {"bn": "bengali", "en": "english"})
        model_config = getattr(getattr(model, "model", None), "config", None)
        model_type = str(getattr(model_config, "model_type", "")).lower()
        # Always pop use_whisper_generation from options so it never leaks
        # into the pipeline __call__ inference options.
        explicit_use_whisper = bool(options.pop("use_whisper_generation", False))
        use_whisper_generation = (model_type == "whisper") or explicit_use_whisper
        # Apply caller-supplied overrides to the call options.
        unknown_overrides = set(overrides) - self._ALLOWED_OVERRIDE_KEYS
        if unknown_overrides:
            raise ValueError(
                f"Unsupported inference override keys: {', '.join(sorted(unknown_overrides))}. "
                f"Allowed: {', '.join(sorted(self._ALLOWED_OVERRIDE_KEYS))}."
            )
        call_options = dict(options)
        call_options.update(overrides)
        if use_whisper_generation and spec.task in ("transcribe", "translate"):
            generate_kwargs["task"] = spec.task
            generate_kwargs["language"] = language_map.get(language, language)
            generate_kwargs["num_beams"] = beam_size
        if use_whisper_generation and spec.initial_prompt:
            tokenizer = getattr(model, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, "get_prompt_ids"):
                try:
                    generate_kwargs.setdefault(
                        "prompt_ids", tokenizer.get_prompt_ids(spec.initial_prompt)
                    )
                except Exception:
                    # Prompting is a quality hint, not a reason to fail a valid
                    # model that does not implement Whisper prompt IDs.
                    pass
        if generate_kwargs:
            call_options["generate_kwargs"] = generate_kwargs
        # Return timestamps by default, but allow caller override.
        call_options.setdefault("return_timestamps", True)
        output = model(str(audio_path), **call_options)
        chunks = output.get("chunks") or []
        normalized: list[BackendSegment] = []
        for chunk in chunks:
            timestamp = chunk.get("timestamp") or (0.0, 0.0)
            start = max(0.0, float(timestamp[0] if timestamp[0] is not None else 0.0))
            raw_end = timestamp[1] if timestamp[1] is not None else start
            end = max(start, float(raw_end))
            normalized.append(
                BackendSegment(start=start, end=end, text=str(chunk.get("text", "")).strip())
            )
        if not normalized and output.get("text"):
            normalized.append(BackendSegment(start=0.0, end=0.0, text=str(output["text"]).strip()))
        return iter(normalized), BackendInfo(language=language, language_probability=0.0)

    def release(self, model: Any) -> None:
        # This backend uses CPU only; Python references are released by the
        # ModelManager followed by gc.collect(). There is no CUDA cache to clear.
        del model

