"""FFmpeg-based normalization of supported media files to 16 kHz mono WAV."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import config


class AudioProcessingError(RuntimeError):
    """Raised for invalid media or FFmpeg conversion failures."""


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _is_pe64_executable(path: Path) -> bool:
    """True if *path* looks like a Windows PE32+ (x64) executable."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            dos_header = handle.read(64)
    except OSError:
        return False
    if len(dos_header) < 64 or dos_header[:2] != b"MZ":
        return False
    pe_offset = struct.unpack_from("<I", dos_header, 0x3C)[0]
    if pe_offset < 64 or pe_offset + 24 > file_size:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(pe_offset)
            if handle.read(4) != b"PE\x00\x00":
                return False
            handle.seek(pe_offset + 24)
            magic = struct.unpack_from("<H", handle.read(2))[0]
    except OSError:
        return False
    return magic == 0x20B  # PE32+ = x64


def _ffmpeg_runs(path: str) -> bool:
    """Return True only when *path* executes and reports itself as FFmpeg."""
    try:
        completed = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    output = (completed.stdout or completed.stderr or "")
    return "ffmpeg version" in output.lower()


def find_ffmpeg() -> str:
    """Prefer the bundled executable, then use FFmpeg from PATH.

    A bundled file that is present but invalid (shim, corrupt, wrong
    architecture) is never silently accepted: it is rejected and the caller
    falls back to PATH FFmpeg, or raises when none is available.
    """
    bundled = config.get_asset_path("ffmpeg.exe")
    if bundled.is_file():
        if _is_pe64_executable(bundled) and _ffmpeg_runs(str(bundled)):
            return str(bundled)
        raise AudioProcessingError(
            "Bundled FFmpeg is invalid or missing. Rebuild the application with a "
            "genuine Windows x64 ffmpeg.exe in the assets folder."
        )
    system = shutil.which("ffmpeg")
    if system and _ffmpeg_runs(system):
        return system
    raise AudioProcessingError(
        "FFmpeg was not found. Place ffmpeg.exe in the application's assets folder "
        "or install FFmpeg and add it to PATH."
    )


def _validate_input(input_path: str | Path) -> Path:
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise AudioProcessingError(f"Input file does not exist: {source}")
    if source.suffix.lower() not in config.SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(config.SUPPORTED_AUDIO_EXTENSIONS))
        raise AudioProcessingError(f"Unsupported file type '{source.suffix}'. Supported: {allowed}")
    return source


def convert_to_wav(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    timeout_seconds: int = 60 * 60,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Convert media to mono, 16 kHz, signed 16-bit PCM WAV.

    If output_path is omitted, a temporary file is created. The caller owns
    cleanup of that file; prefer :func:`converted_audio` for automatic cleanup.

    When *cancel_event* is set, the FFmpeg subprocess is terminated and the
    temporary output is removed; :class:`AudioProcessingError` is raised so no
    incomplete result is exposed.
    """
    source = _validate_input(input_path)
    ffmpeg = find_ffmpeg()
    final_target = Path(output_path).expanduser().resolve() if output_path is not None else None
    if final_target is not None:
        final_target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix=".btp_audio_", suffix=".wav", dir=str(final_target.parent))
    else:
        fd, temporary_name = tempfile.mkstemp(prefix="btp_audio_", suffix=".wav")
    os.close(fd)
    temporary_target = Path(temporary_name)
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "wav", str(temporary_target),
    ]
    try:
        proc = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_creation_flags(),
        )
    except OSError as exc:
        temporary_target.unlink(missing_ok=True)
        raise AudioProcessingError(f"Could not start FFmpeg: {exc}") from exc

    deadline = None
    if timeout_seconds and timeout_seconds > 0:
        deadline = time.monotonic() + timeout_seconds
    stderr_chunks = []
    stderr_lock = threading.Lock()

    def _drain_stderr() -> None:
        try:
            for line in proc.stderr:
                with stderr_lock:
                    stderr_chunks.append(line)
        except (OSError, ValueError):
            pass

    returncode = None
    reader = threading.Thread(target=_drain_stderr, name="btp-ffmpeg-stderr", daemon=True)
    reader.start()
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                temporary_target.unlink(missing_ok=True)
                raise AudioProcessingError("Audio conversion cancelled by user.")
            if proc.poll() is not None:
                returncode = proc.returncode if proc.returncode is not None else proc.poll()
                break
            if deadline is not None and time.monotonic() > deadline:
                proc.kill()
                proc.wait(timeout=5)
                temporary_target.unlink(missing_ok=True)
                raise AudioProcessingError("FFmpeg conversion timed out.")
            time.sleep(0.05)
    finally:
        reader.join(timeout=5)
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.stderr.close()
        except Exception:
            pass

    detail = ("".join(stderr_chunks) or "FFmpeg returned no diagnostic output.").strip()

    if returncode != 0 or not temporary_target.is_file() or temporary_target.stat().st_size == 0:
        temporary_target.unlink(missing_ok=True)
        raise AudioProcessingError(f"Audio conversion failed: {detail[-2000:]}")

    try:
        with wave.open(str(temporary_target), "rb") as wav_file:
            if wav_file.getframerate() != 16000 or wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
                raise AudioProcessingError("FFmpeg output is not 16 kHz mono PCM-16 WAV.")
    except (wave.Error, EOFError, AudioProcessingError) as exc:
        temporary_target.unlink(missing_ok=True)
        if isinstance(exc, AudioProcessingError):
            raise
        raise AudioProcessingError(f"FFmpeg produced an invalid WAV file: {exc}") from exc
    if final_target is not None:
        os.replace(temporary_target, final_target)
        return final_target
    return temporary_target


def get_wav_duration_seconds(wav_path: str | Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wav_file:
            rate = wav_file.getframerate()
            if rate <= 0:
                raise AudioProcessingError("Invalid WAV sample rate.")
            return wav_file.getnframes() / float(rate)
    except (wave.Error, OSError, EOFError) as exc:
        raise AudioProcessingError(f"Could not read WAV duration: {exc}") from exc


@contextmanager
def converted_audio(input_path: str | Path, cancel_event: Optional[threading.Event] = None) -> Iterator[Path]:
    """Context manager that always removes the generated temporary WAV.

    *cancel_event* is propagated to FFmpeg so a user cancellation terminates
    the subprocess and removes the temporary output.
    """
    temporary = convert_to_wav(input_path, cancel_event=cancel_event)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)
