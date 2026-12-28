"""Backend-independent transcription service with Bangla/English defaults."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Optional

from core.audio_processor import converted_audio
from core.model_manager import ModelManager, get_default_model_manager
from security.hwid import get_device_id
from security.license_manager import LicenseManager
from security.trial_tracker import TrialStore


@dataclass(frozen=True)
class TranscriptionSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    language: str
    language_probability: float
    duration: float
    segments: tuple[TranscriptionSegment, ...]
    model_id: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(segment.text.strip() for segment in self.segments if segment.text.strip())


ProgressCallback = Optional[Callable[[float | None, str], None]]
SegmentCallback = Optional[Callable[[TranscriptionSegment], None]]


class TranscriptionError(RuntimeError):
    """Raised when transcription cannot be completed."""


class TranscriptionCancelledError(TranscriptionError):
    """Raised when transcription is cancelled before completion."""


class Transcriber:
    def __init__(
        self,
        model_manager: ModelManager | None = None,
        *,
        license_manager: LicenseManager | None = None,
        trial_tracker: TrialStore | None = None,
        enforce_access: bool = True,
    ) -> None:
        self.model_manager = model_manager or get_default_model_manager()
        self.license_manager = license_manager or LicenseManager()
        self.trial_tracker = trial_tracker
        self.enforce_access = enforce_access

    @staticmethod
    def _check_cancelled(cancel_event) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcription cancelled.")

    @staticmethod
    def _normalize_segment(raw_segment) -> TranscriptionSegment:
        if isinstance(raw_segment, dict):
            raw_start = raw_segment.get("start", 0.0)
            raw_end = raw_segment.get("end", raw_start)
            raw_text = raw_segment.get("text", "")
        else:
            raw_start = raw_segment.start
            raw_end = raw_segment.end
            raw_text = raw_segment.text
        start = max(0.0, float(raw_start))
        end = max(start, float(raw_end))
        return TranscriptionSegment(start=start, end=end, text=str(raw_text).strip())

    @staticmethod
    def _start_trial_heartbeat(trial_tracker, reservation_id: str | None):
        """Keep long first-run downloads/inference from expiring a live trial slot."""
        renew = getattr(trial_tracker, "renew", None)
        if not reservation_id or not callable(renew):
            return None, None
        ttl = float(getattr(trial_tracker, "reservation_ttl_seconds", 1800.0))
        interval = max(0.05, min(60.0, ttl / 3.0))
        stop_event = threading.Event()

        def heartbeat() -> None:
            while not stop_event.wait(interval):
                try:
                    renew(reservation_id)
                except Exception:
                    # A transient mirror/IO issue may recover on the next
                    # heartbeat. Final commit remains authoritative.
                    continue

        worker = threading.Thread(
            target=heartbeat,
            name="btp-trial-reservation-heartbeat",
            daemon=True,
        )
        worker.start()
        return stop_event, worker

    @staticmethod
    def _stop_trial_heartbeat(stop_event, worker) -> None:
        if stop_event is not None:
            stop_event.set()
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)

    def transcribe(
        self,
        input_path: str,
        language: str,
        *,
        progress_callback: ProgressCallback = None,
        segment_callback: SegmentCallback = None,
        beam_size: int = 5,
        model_id: str | None = None,
        cancel_event=None,
    ) -> TranscriptionResult:
        normalized = self.model_manager.normalize_language(language)
        try:
            self._check_cancelled(cancel_event)
            if progress_callback:
                progress_callback(0.02, "Converting media to 16 kHz mono WAV")
            with converted_audio(input_path, cancel_event=cancel_event) as wav_path:
                from core.audio_processor import get_wav_duration_seconds

                self._check_cancelled(cancel_event)
                duration = get_wav_duration_seconds(wav_path)
                trial_to_consume = None
                reservation_id: str | None = None
                uses_reservation = False
                heartbeat_stop = None
                heartbeat_worker = None
                if self.enforce_access:
                    device_id = get_device_id()
                    status = self.license_manager.get_status(device_id)
                    if not status.activated:
                        trial_to_consume = self.trial_tracker or TrialStore(device_id=device_id)
                        uses_reservation = (
                            hasattr(trial_to_consume, "reserve")
                            and hasattr(trial_to_consume, "commit")
                            and hasattr(trial_to_consume, "release")
                        )
                        if uses_reservation:
                            reservation_id = trial_to_consume.reserve(duration)
                        else:
                            trial_to_consume.ensure_eligible(duration)

                try:
                    if uses_reservation and reservation_id is not None:
                        heartbeat_stop, heartbeat_worker = self._start_trial_heartbeat(
                            trial_to_consume, reservation_id
                        )
                    model_progress = (
                        lambda fraction, message: progress_callback(
                            0.08 + fraction * 0.12, message
                        )
                    ) if progress_callback else None
                    collected: list[TranscriptionSegment] = []
                    with self.model_manager.using_model(
                        normalized, model_progress, model_id=model_id
                    ) as model:
                        self._check_cancelled(cancel_event)
                        if progress_callback:
                            # Inference is streamed segment-by-segment, but
                            # faster-whisper exposes no reliable whole-file percent.
                            progress_callback(None, "Transcribing audio (CPU inference)")
                        # The selected backend owns inference-specific options.
                        # Transcriber only uses the stable cross-backend contract.
                        segments_iterator = None
                        try:
                            segments_iterator, info = model.transcribe(
                                str(wav_path),
                                language=normalized,
                                beam_size=beam_size,
                            )
                            for raw_segment in segments_iterator:
                                self._check_cancelled(cancel_event)
                                segment = self._normalize_segment(raw_segment)
                                collected.append(segment)
                                # Never expose transcript output to the user before trial usage is committed.
                                if segment_callback and trial_to_consume is None:
                                    segment_callback(segment)
                            probability = float(getattr(info, "language_probability", 0.0) or 0.0)
                            used_model_id = getattr(getattr(model, "spec", None), "id", model_id)
                        finally:
                            # Drop the lazy iterator and the caller's wrapper reference
                            # before releasing the manager lock, even on errors/cancellation.
                            close_iter = getattr(segments_iterator, "close", None)
                            if callable(close_iter):
                                close_iter()
                            del segments_iterator
                            del model

                    # Commit trial usage before any transcript becomes visible or returned.
                    if trial_to_consume is not None:
                        if uses_reservation:
                            assert reservation_id is not None
                            trial_to_consume.commit(reservation_id)
                            reservation_id = None
                        else:
                            trial_to_consume.record_successful_transcription(duration)
                        if segment_callback:
                            for segment in collected:
                                segment_callback(segment)

                    if progress_callback:
                        progress_callback(1.0, "Transcription complete")
                    return TranscriptionResult(
                        language=normalized,
                        language_probability=probability,
                        duration=duration,
                        segments=tuple(collected),
                        model_id=used_model_id,
                    )
                except BaseException:
                    self._stop_trial_heartbeat(heartbeat_stop, heartbeat_worker)
                    if trial_to_consume is not None and uses_reservation and reservation_id is not None:
                        try:
                            trial_to_consume.release(reservation_id)
                        except Exception:
                            pass
                    raise
                finally:
                    self._stop_trial_heartbeat(heartbeat_stop, heartbeat_worker)
        except Exception as exc:
            if isinstance(exc, TranscriptionError):
                raise
            raise TranscriptionError(str(exc)) from exc

