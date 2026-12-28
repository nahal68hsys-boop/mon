from contextlib import contextmanager
from types import SimpleNamespace
import threading
import time

import pytest

from core.transcriber import Transcriber, TranscriptionCancelledError, TranscriptionError
from security.trial_tracker import TrialError, TrialStore


class FakeModel:
    def transcribe(self, wav_path, **kwargs):
        assert kwargs["language"] == "bn"
        assert kwargs["beam_size"] == 5
        segments = iter([
            SimpleNamespace(start=0.0, end=1.2, text="হ্যালো world"),
            SimpleNamespace(start=1.2, end=2.4, text="test"),
        ])
        return segments, SimpleNamespace(language_probability=0.98)


class FakeModelManager:
    def normalize_language(self, language):
        return "bn"

    @contextmanager
    def using_model(self, language, progress_callback=None, *, model_id=None):
        assert language == "bn"
        assert model_id in (None, "bn-preferred")
        yield FakeModel()


class FakeLicenseManager:
    def __init__(self, activated):
        self.activated = activated

    def get_status(self, device_id):
        return SimpleNamespace(activated=self.activated)


def test_transcriber_withholds_trial_segments_until_commit_and_consumes_slot(tmp_path, monkeypatch):
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _path: 90.0)
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-ABCD-1234-EF90")

    trial = TrialStore(f"BTP-ABCD-1234-EF90-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    delivered = []
    commit_states = []

    class ObservingManager(FakeModelManager):
        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            class CheckingModel:
                def transcribe(self, wav_path, **kwargs):
                    def gen():
                        # Reservation must be active while inference runs, and
                        # segment_callback must not have fired yet in trial mode.
                        commit_states.append((trial.get_used_count(), trial.get_active_reservation_count(), len(delivered)))
                        yield SimpleNamespace(start=0.0, end=1.2, text="হ্যালো world")
                    return gen(), SimpleNamespace(language_probability=0.98)

            yield CheckingModel()

    service = Transcriber(
        ObservingManager(),
        license_manager=FakeLicenseManager(False),
        trial_tracker=trial,
    )
    result = service.transcribe(
        "example.mp3",
        "বাংলা",
        model_id="bn-preferred",
        segment_callback=delivered.append,
    )
    assert result.text == "হ্যালো world"
    assert result.model_id == "bn-preferred"
    assert commit_states == [(0, 1, 0)]
    assert [seg.text for seg in delivered] == ["হ্যালো world"]
    assert trial.get_used_count() == 1
    assert trial.get_active_reservation_count() == 0
    assert trial.get_remaining() == 2


def test_transcriber_streams_segments_live_and_skips_trial_for_pro_license(tmp_path, monkeypatch):
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _path: 90.0)
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-ABCD-1234-EF90")

    trial = TrialStore(f"BTP-ABCD-1234-EF90-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    live_counts = []
    delivered = []

    class LiveCheckManager(FakeModelManager):
        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            class LiveModel:
                def transcribe(self, wav_path, **kwargs):
                    def gen():
                        yield SimpleNamespace(start=0.0, end=1.0, text="one")
                        live_counts.append(len(delivered))
                        yield SimpleNamespace(start=1.0, end=2.0, text="two")
                    return gen(), SimpleNamespace(language_probability=0.95)

            yield LiveModel()

    service = Transcriber(
        LiveCheckManager(),
        license_manager=FakeLicenseManager(True),
        trial_tracker=trial,
    )
    result = service.transcribe("example.mp3", "bn", segment_callback=delivered.append)
    assert result.text == "one\ntwo"
    assert live_counts == [1]
    assert len(delivered) == 2
    assert trial.get_used_count() == 0
    assert trial.get_remaining() == 3


def test_transcriber_cancellation_releases_reservation_without_exposing_segments(tmp_path, monkeypatch):
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    cancel = threading.Event()
    delivered = []

    class CancellingModel:
        def transcribe(self, wav_path, **kwargs):
            def gen():
                yield SimpleNamespace(start=0.0, end=1.0, text="first")
                cancel.set()
                yield SimpleNamespace(start=1.0, end=2.0, text="second")
            return gen(), SimpleNamespace(language_probability=0.9)

    class CancellingManager(FakeModelManager):
        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            yield CancellingModel()

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _path: 45.0)
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-ABCD-1234-EF90")
    trial = TrialStore(f"BTP-ABCD-1234-EF90-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    service = Transcriber(
        CancellingManager(),
        license_manager=FakeLicenseManager(False),
        trial_tracker=trial,
    )
    with pytest.raises(TranscriptionCancelledError):
        service.transcribe("example.mp3", "bn", cancel_event=cancel, segment_callback=delivered.append)
    assert delivered == []
    assert trial.get_used_count() == 0
    assert trial.get_active_reservation_count() == 0
    assert trial.get_remaining() == 3

    # Also verify a commit failure prevents transcript exposure and releases reservation.
    commit_fail_service = Transcriber(
        FakeModelManager(),
        license_manager=FakeLicenseManager(False),
        trial_tracker=trial,
    )
    monkeypatch.setattr(trial, "commit", lambda _res_id: (_ for _ in ()).throw(TrialError("commit failed")))
    with pytest.raises(TranscriptionError, match="commit failed"):
        commit_fail_service.transcribe("example.mp3", "bn", segment_callback=delivered.append)
    assert delivered == []
    assert trial.get_used_count() == 0
    assert trial.get_active_reservation_count() == 0
    assert trial.get_remaining() == 3


def test_transcriber_inference_error_and_commit_failure_never_expose_trial_output(tmp_path, monkeypatch):
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _path: 45.0)
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-ABCD-1234-EF90")

    trial = TrialStore(f"BTP-ABCD-1234-EF90-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    delivered = []

    class FailingModel:
        def transcribe(self, wav_path, **kwargs):
            def gen():
                yield SimpleNamespace(start=0.0, end=1.0, text="partial")
                raise RuntimeError("boom during inference")
            return gen(), SimpleNamespace(language_probability=0.9)

    class FailingManager(FakeModelManager):
        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            yield FailingModel()

    service = Transcriber(
        FailingManager(),
        license_manager=FakeLicenseManager(False),
        trial_tracker=trial,
    )
    with pytest.raises(TranscriptionError, match="boom during inference"):
        service.transcribe("example.mp3", "bn", segment_callback=delivered.append)
    assert delivered == []
    assert trial.get_used_count() == 0
    assert trial.get_active_reservation_count() == 0


def test_transcriber_renews_trial_reservation_during_long_inference(monkeypatch):
    @contextmanager
    def fake_audio(_input, cancel_event=None):
        yield "temp.wav"

    class HeartbeatTrial:
        reservation_ttl_seconds = 0.15

        def __init__(self):
            self.renewals = 0
            self.committed = False

        def reserve(self, _duration):
            return "reservation-1"

        def renew(self, reservation_id):
            assert reservation_id == "reservation-1"
            self.renewals += 1
            return True

        def commit(self, reservation_id):
            assert reservation_id == "reservation-1"
            self.committed = True
            return 2

        def release(self, reservation_id):
            assert reservation_id == "reservation-1"
            return True

    class SlowModel:
        def transcribe(self, _wav_path, **_kwargs):
            def segments():
                time.sleep(0.13)
                yield SimpleNamespace(start=0.0, end=1.0, text="renewed")
            return segments(), SimpleNamespace(language_probability=0.9)

    class SlowManager(FakeModelManager):
        @contextmanager
        def using_model(self, language, progress_callback=None, *, model_id=None):
            yield SlowModel()

    monkeypatch.setattr("core.transcriber.converted_audio", fake_audio)
    monkeypatch.setattr("core.audio_processor.get_wav_duration_seconds", lambda _path: 45.0)
    monkeypatch.setattr("core.transcriber.get_device_id", lambda: "BTP-ABCD-1234-EF90")
    trial = HeartbeatTrial()
    service = Transcriber(
        SlowManager(),
        license_manager=FakeLicenseManager(False),
        trial_tracker=trial,
    )

    result = service.transcribe("example.mp3", "bn")
    assert result.text == "renewed"
    assert trial.renewals >= 1
    assert trial.committed is True
