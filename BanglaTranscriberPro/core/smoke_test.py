"""End-to-end check run by CI against the built exe: --smoke-test <log file>."""
from __future__ import annotations

import dataclasses
import math
import struct
import tempfile
import traceback
import wave
from pathlib import Path


def run(log_path: str) -> int:
    log = Path(log_path)
    log.write_text("", encoding="utf-8")

    def note(message: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    try:
        from core.audio_processor import converted_audio
        from core.model_manager import ModelManager

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            source = Path(folder) / "tone.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(8000)
                audio.writeframes(b"".join(
                    struct.pack("<h", int(8000 * math.sin(i / 3))) for i in range(16000)
                ))

            manager = ModelManager()
            base = next(s for s in manager.registry.list_models("en") if s.backend == "faster_whisper")
            # A tiny public model keeps CI fast while using the app's real code.
            spec = dataclasses.replace(
                base, id="smoke-tiny", repo_id="Systran/faster-whisper-tiny",
                revision=None, local_dir="_smoke-test",
            )
            manager.registry.get_for_language = lambda *_a, **_k: spec
            backend = manager.backends.get(spec.backend)
            # This tiny repository has no preprocessor file.
            backend.validate_model = lambda directory, _spec: (Path(directory) / "model.bin").is_file()

            with converted_audio(source) as wav_path:
                note("FFmpeg conversion OK")
                with manager.using_model("en", lambda _f, message: note(message), model_id=spec.id) as session:
                    segments, _info = session.transcribe(str(wav_path), language="en")
                    note(f"Transcription OK ({len(list(segments))} segments)")
            manager.unload()
        return 0
    except BaseException:
        note(traceback.format_exc())
        return 1
