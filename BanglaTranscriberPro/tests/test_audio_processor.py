import subprocess
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import audio_processor


def _write_wav(path: Path):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x00\x00" * 1600)


class _FakeStream:
    def __init__(self, lines=()):
        self._lines = list(lines)
        self._i = 0
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._i < len(self._lines):
            line = self._lines[self._i]
            self._i += 1
            return line
        raise StopIteration

    def read(self):
        return b""

    def close(self):
        self.closed = True


class _FakePopen:
    """Fake FFmpeg process that stays running until terminate() is called."""
    def __init__(self, command, *, should_exit=False, **kwargs):
        self.command = command
        self.stdout = _FakeStream()
        self.stderr = _FakeStream()
        self._exit = should_exit
        self.terminated = False
        self.killed = False
        self.returncode = None

    def poll(self):
        return 0 if self._exit else None

    def terminate(self):
        self.terminated = True
        self.returncode = -1

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.returncode = self.returncode if self.returncode is not None else 0
        return self.returncode


def test_convert_to_wav_creates_normalized_wav_and_cleans_temp(tmp_path, monkeypatch):
    source = tmp_path / "input.mp3"
    source.write_bytes(b"dummy")
    monkeypatch.setattr(audio_processor, "find_ffmpeg", lambda: "ffmpeg-test")

    def fake_popen(command, **kwargs):
        _write_wav(Path(command[-1]))
        return _FakePopen(command, should_exit=True)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    final_path = tmp_path / "result.wav"
    output = audio_processor.convert_to_wav(source, final_path)
    assert output == final_path
    assert audio_processor.get_wav_duration_seconds(output) == pytest.approx(0.1)
    assert not list(tmp_path.glob(".btp_audio_*.wav"))


def test_convert_to_wav_cancellation_terminates_ffmpeg_and_cleans_temp(tmp_path, monkeypatch):
    source = tmp_path / "input.mp3"
    source.write_bytes(b"dummy")
    monkeypatch.setattr(audio_processor, "find_ffmpeg", lambda: "ffmpeg-test")

    created = []

    def fake_popen(command, **kwargs):
        proc = _FakePopen(command)
        created.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    cancel_event = threading.Event()
    cancel_event.set()  # cancel immediately: conversion must not produce output
    final_path = tmp_path / "result.wav"
    with pytest.raises(audio_processor.AudioProcessingError, match="cancelled"):
        audio_processor.convert_to_wav(source, final_path, cancel_event=cancel_event)
    assert created, "FFmpeg subprocess must be started"
    assert created[0].terminated, "FFmpeg must be terminated on cancellation"
    assert not final_path.is_file(), "No output file may remain after cancellation"
    assert not list(tmp_path.glob(".btp_audio_*.wav")), "Temporary output must be removed on cancellation"


def test_missing_input_is_rejected(tmp_path):
    with pytest.raises(audio_processor.AudioProcessingError, match="does not exist"):
        audio_processor.convert_to_wav(tmp_path / "missing.mp3")


def test_ffmpeg_performs_real_audio_conversion(tmp_path):
    """Regression: real FFmpeg (bundled on Windows, PATH on dev) converts audio.

    Creates a stereo 44.1 kHz WAV, converts to the app's canonical 16 kHz mono
    PCM-16 WAV, and asserts the output file exists, is non-empty, and decodes as
    the expected format. Exercises find_ffmpeg() + convert_to_wav() end-to-end.
    """
    import wave

    ffmpeg = audio_processor.find_ffmpeg()
    assert ffmpeg, "FFmpeg must be locatable"

    # Build a stereo 44.1 kHz WAV input (non-canonical format).
    input_wav = tmp_path / "input_stereo.wav"
    with wave.open(str(input_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x00" * 4410)  # ~0.1 s of silence per channel

    output_wav = tmp_path / "output_mono_16k.wav"
    result = audio_processor.convert_to_wav(input_wav, output_wav)

    assert result.is_file(), "FFmpeg must produce an output file"
    assert result.stat().st_size > 0, "Conversion output must be non-empty"
    assert result == output_wav

    with wave.open(str(result), "rb") as w:
        assert w.getframerate() == 16000, "Output must be 16 kHz"
        assert w.getnchannels() == 1, "Output must be mono"
        assert w.getsampwidth() == 2, "Output must be PCM-16"
        assert w.getnframes() > 0, "Output must contain audio frames"
