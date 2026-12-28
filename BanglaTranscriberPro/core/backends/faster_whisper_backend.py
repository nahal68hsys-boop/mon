"""CTranslate2/faster-whisper adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.backends.base_backend import BaseASRBackend, BackendInfo, BackendSegment


class FasterWhisperBackend(BaseASRBackend):
    backend_id = "faster_whisper"
    SUPPORTED_CPU_COMPUTE_TYPES = ("int8", "int8_float32", "float32", "auto", "default")
    SUPPORTED_TASKS = ("transcribe", "translate")
    REQUIRED_FILES = (
        "model.bin",
        "config.json",
        "tokenizer.json",
        "preprocessor_config.json",
    )

    def validate_spec(self, spec: Any) -> None:
        device = str(getattr(spec, "device", "cpu") or "cpu").strip().lower()
        if device != "cpu":
            raise ValueError(f"Backend '{self.backend_id}' supports CPU only, got device '{device}'.")
        compute_type = str(getattr(spec, "compute_type", "int8") or "int8").strip().lower()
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
        if not model_dir.is_dir():
            return False
        names = [n for n in self.REQUIRED_FILES if n != "preprocessor_config.json"]
        if not all((model_dir / name).is_file() for name in names):
            return False
        # Some conversions ship processor_config.json instead.
        if not any((model_dir / n).is_file() for n in ("preprocessor_config.json", "processor_config.json")):
            return False
        return (model_dir / "model.bin").stat().st_size > 0

    def load_model(self, model_dir: Path, spec: Any) -> Any:
        self.validate_spec(spec)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "The faster-whisper backend is not installed. Install requirements.txt."
            ) from exc
        return WhisperModel(
            str(model_dir),
            device=spec.device,
            compute_type=spec.compute_type,
            cpu_threads=spec.cpu_threads,
            num_workers=1,
        )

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
        options.update(overrides)
        # max_length is a model attribute, not a transcribe() argument.
        max_length = options.pop("max_length", None)
        if max_length:
            model.max_length = int(max_length)
        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            task=spec.task,
            beam_size=beam_size,
            initial_prompt=spec.initial_prompt or None,
            **options,
        )

        def _normalized_segments():
            try:
                for seg in segments:
                    start = max(0.0, float(seg.start))
                    end = max(start, float(seg.end))
                    yield BackendSegment(
                        start=start,
                        end=end,
                        text=str(seg.text).strip(),
                    )
            finally:
                close = getattr(segments, "close", None)
                if callable(close):
                    close()

        normalized_info = BackendInfo(
            language=getattr(info, "language", language),
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        )
        return _normalized_segments(), normalized_info

