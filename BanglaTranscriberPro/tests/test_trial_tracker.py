import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import security.trial_tracker as _trial_tracker
from security.trial_tracker import (
    TrialError,
    TrialFileTooLong,
    TrialLimitReached,
    TrialStateCorrupt,
    TrialStore,
)

DEVICE = "BTP-ABCD-1234-EF90"


def _mp_reserve_and_commit_worker(cache_dir_str: str, device_id: str, hold_seconds: float, queue) -> None:
    # Spawn child processes re-import modules and do not inherit the parent's
    # conftest winreg isolation. Isolate each child from the real Windows
    # registry so the shared file cache (not HKCU) serializes trial slots.
    # Production code is unchanged: real Windows machines keep real winreg.
    _trial_tracker.winreg = None
    store = TrialStore(device_id, cache_dir=cache_dir_str)
    try:
        reservation_id = store.reserve(30.0)
        if hold_seconds > 0:
            time.sleep(hold_seconds)
        store.commit(reservation_id)
        queue.put("ok")
    except TrialLimitReached:
        queue.put("limit")
    except Exception as exc:  # pragma: no cover - surfaced in assertion
        queue.put(f"error:{type(exc).__name__}:{exc}")


def test_trial_allows_three_successful_files(tmp_path):
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    assert tracker.get_remaining() == 3
    assert tracker.record_successful_transcription(179.9) == 2
    assert tracker.record_successful_transcription(180.0) == 1
    assert tracker.record_successful_transcription(30.0) == 0
    assert tracker.get_used_count() == 3
    with pytest.raises(TrialLimitReached):
        tracker.ensure_eligible(30.0)


def test_trial_rejects_audio_over_three_minutes(tmp_path):
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    with pytest.raises(TrialFileTooLong):
        tracker.ensure_eligible(180.01)


def test_trial_state_corruption_fails_closed(tmp_path):
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    tracker.record_successful_transcription(20)
    # Simulate a corrupt state file by making both _read_file and
    # _read_registry return (True, None) - file exists but data is undecodable.
    # This triggers TrialStateCorrupt in _load_state_unlocked because records
    # exist but none are valid.
    tracker._read_file = lambda: (True, None)
    tracker._read_registry = lambda: (True, None)
    with pytest.raises(TrialStateCorrupt):
        tracker.get_used_count()


def test_concurrent_instances_cannot_exceed_trial_count(tmp_path):
    cache = tmp_path / ".sys_cache"
    trial_device_id = f"{DEVICE}-{tmp_path.name}"
    stores = [TrialStore(trial_device_id, cache_dir=cache) for _ in range(8)]

    def record(store):
        try:
            store.record_successful_transcription(30)
            return True
        except TrialLimitReached:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(record, stores))
    assert sum(outcomes) == 3
    assert stores[0].get_used_count() == 3


def test_multiprocess_instances_cannot_claim_same_trial_slot(tmp_path):
    cache = tmp_path / ".sys_cache"
    seed = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=cache)
    # Leave exactly 2 trial slots available, then race 6 processes concurrently.
    assert seed.record_successful_transcription(25.0) == 2

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_mp_reserve_and_commit_worker,
            args=(str(cache), f"{DEVICE}-{tmp_path.name}", 0.05, queue),
        )
        for _ in range(6)
    ]
    for proc in processes:
        proc.start()
    for proc in processes:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    results = [queue.get(timeout=5) for _ in processes]
    assert results.count("ok") == 2
    assert results.count("limit") == 4
    assert seed.get_used_count() == 3
    assert seed.get_active_reservation_count() == 0
    assert seed.get_remaining() == 0


def test_reservation_commit_release_and_ttl_recovery(tmp_path, monkeypatch):
    import security.trial_tracker as trial_module

    now = [1_700_000_000.0]
    monkeypatch.setattr(trial_module, "time", type("FakeTime", (), {"time": staticmethod(lambda: now[0])})())
    cache = tmp_path / ".sys_cache"
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=cache)

    r1 = tracker.reserve(45.0)
    assert tracker.get_used_count() == 0
    assert tracker.get_active_reservation_count() == 1
    assert tracker.get_remaining() == 2

    # Release frees slot without counting as used.
    assert tracker.release(r1) is True
    assert tracker.release(r1) is False
    assert tracker.get_used_count() == 0
    assert tracker.get_active_reservation_count() == 0
    assert tracker.get_remaining() == 3

    # Reserve all 3 slots; a 4th reservation must fail until one is released or expires.
    a = tracker.reserve(20.0)
    b = tracker.reserve(20.0)
    c = tracker.reserve(20.0, ttl_seconds=0.05)
    with pytest.raises(TrialLimitReached):
        tracker.reserve(20.0)

    # Wait for the short-lived crashed/interrupted reservation to expire and auto-recover.
    now[0] += 0.08
    assert tracker.get_active_reservation_count() == 2
    assert tracker.get_remaining() == 1
    with pytest.raises(TrialError, match="missing or expired"):
        tracker.commit(c)

    assert tracker.commit(a) == 1
    assert tracker.commit(b) == 1
    assert tracker.get_used_count() == 2
    assert tracker.get_remaining() == 1


def test_versioned_mirror_recovers_partial_registry_write_without_resurrecting_reservation(
    tmp_path, monkeypatch
):
    import security.trial_tracker as trial_module

    class FakeKey:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class FakeWinreg:
        HKEY_CURRENT_USER = object()
        KEY_READ = 1
        KEY_WRITE = 2
        REG_SZ = 1
        values = {}
        fail_writes = False

        @classmethod
        def OpenKey(cls, _root, path, _options, _access):
            if path not in cls.values:
                raise FileNotFoundError(path)
            return FakeKey(path)

        @classmethod
        def CreateKeyEx(cls, _root, path, _options, _access):
            cls.values.setdefault(path, {})
            return FakeKey(path)

        @classmethod
        def QueryValueEx(cls, key, name):
            if name not in cls.values.get(key.path, {}):
                raise FileNotFoundError(name)
            return cls.values[key.path][name], cls.REG_SZ

        @classmethod
        def SetValueEx(cls, key, name, _reserved, value_type, value):
            if cls.fail_writes:
                raise OSError("injected registry write failure")
            cls.values.setdefault(key.path, {})[name] = value

    FakeWinreg.values = {}
    FakeWinreg.fail_writes = False
    monkeypatch.setattr(trial_module, "winreg", FakeWinreg)
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")

    reservation = tracker.reserve(30.0)
    assert tracker.get_active_reservation_count() == 1

    # A commit whose AppData write succeeds but Registry mirror fails is
    # committed exactly once. The subsequent read repairs Registry from the
    # newer generation; it must not resurrect the stale active reservation.
    FakeWinreg.fail_writes = True
    assert tracker.commit(reservation) == 2
    FakeWinreg.fail_writes = False

    assert tracker.get_used_count() == 1
    assert tracker.get_active_reservation_count() == 0
    assert tracker.get_remaining() == 2

    file_state = tracker._decode_state(
        __import__("base64").b64decode(tracker.state_file.read_text(encoding="ascii"))
    )
    registry_state = tracker._decode_state(
        __import__("base64").b64decode(FakeWinreg.values[tracker.REGISTRY_PATH][tracker.REGISTRY_VALUE])
    )
    assert file_state == registry_state


def test_live_reservation_can_be_renewed_before_original_expiry(tmp_path, monkeypatch):
    import security.trial_tracker as trial_module

    now = [1_700_000_000.0]
    monkeypatch.setattr(trial_module, "time", type("FakeTime", (), {"time": staticmethod(lambda: now[0])})())
    tracker = TrialStore(
        f"{DEVICE}-{tmp_path.name}",
        cache_dir=tmp_path / ".sys_cache",
        reservation_ttl_seconds=30.0,
    )
    reservation = tracker.reserve(30.0)
    now[0] += 29.0
    assert tracker.renew(reservation) is True
    now[0] += 29.0
    assert tracker.commit(reservation) == 2
    assert tracker.get_used_count() == 1


def test_trial_rejects_non_finite_duration_and_avoids_redundant_writes(tmp_path):
    tracker = TrialStore(f"{DEVICE}-{tmp_path.name}", cache_dir=tmp_path / ".sys_cache")
    with pytest.raises(TrialError):
        tracker.ensure_eligible(float("nan"))
    with pytest.raises(TrialError):
        tracker.ensure_eligible(float("inf"))

    tracker.record_successful_transcription(10.0)
    before = tracker.state_file.read_text(encoding="ascii")
    assert tracker.get_remaining() == 2
    assert tracker.state_file.read_text(encoding="ascii") == before


def _fresh_registry():
    """Return an isolated, in-memory winreg fake (one instance per test)."""
    import security.trial_tracker as trial_module

    class FakeKey:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeWinreg:
        HKEY_CURRENT_USER = object()
        KEY_READ = 1
        KEY_WRITE = 2
        REG_SZ = 1

        def __init__(self):
            self.values = {}

        def OpenKey(self, _root, path, _options, _access):
            if path not in self.values:
                raise FileNotFoundError(path)
            return FakeKey(path)

        def QueryValueEx(self, key, name):
            if name not in self.values.get(key.path, {}):
                raise FileNotFoundError(name)
            return self.values[key.path][name], self.REG_SZ

    return FakeWinreg()


def _registry_value_for(device_id: str, used_count: int) -> str:
    """Encode a committed trial state for *device_id* as a base64 registry string."""
    import base64
    import security.trial_tracker as trial_module

    writer_cache = __import__("tempfile").mkdtemp(prefix="trial-writer-")
    writer = trial_module.TrialStore(device_id, cache_dir=writer_cache)
    writer.record_successful_transcription(20.0)
    # Adjust used_count to the requested value by rewriting the latest generation.
    state = writer._decode_state(
        base64.b64decode(writer.state_file.read_text(encoding="ascii"), validate=True)
    )
    writer._persist(used_count, state[1], generation=state[2])
    return writer.state_file.read_text(encoding="ascii").strip()


def test_mismatched_device_id_in_registry_fails_closed(tmp_path, monkeypatch):
    """A registry record bound to another device must fail closed, never look like a first run."""
    import security.trial_tracker as trial_module

    reg = _fresh_registry()
    encoded = _registry_value_for("BTP-DEVICE-A", 1)
    reg.values.setdefault(trial_module.TrialStore.REGISTRY_PATH, {})[
        trial_module.TrialStore.REGISTRY_VALUE
    ] = encoded
    monkeypatch.setattr(trial_module, "winreg", reg)

    reader_cache = tmp_path / "reader_cache"  # no AppData file store
    reader = trial_module.TrialStore("BTP-DEVICE-B", cache_dir=reader_cache)
    # Mismatched device ID: not a first run, not 3 fresh files.
    with pytest.raises(trial_module.TrialStateCorrupt):
        reader.get_used_count()
    with pytest.raises(trial_module.TrialStateCorrupt):
        reader.get_remaining()


def test_registry_only_mismatch_does_not_start_new_trial(tmp_path, monkeypatch):
    """AppData absent + mismatched registry record must not yield a fresh 3-file trial."""
    import security.trial_tracker as trial_module

    reg = _fresh_registry()
    encoded = _registry_value_for("BTP-DEVICE-X", 0)
    reg.values.setdefault(trial_module.TrialStore.REGISTRY_PATH, {})[
        trial_module.TrialStore.REGISTRY_VALUE
    ] = encoded
    monkeypatch.setattr(trial_module, "winreg", reg)

    tracker = trial_module.TrialStore("BTP-DEVICE-Y", cache_dir=tmp_path / "empty_cache")
    with pytest.raises(trial_module.TrialStateCorrupt):
        tracker.get_remaining()


def test_registry_read_failure_handled_safely_uses_file_store(tmp_path, monkeypatch):
    """A registry hive read failure must not crash a valid file-backed trial."""
    import security.trial_tracker as trial_module

    tracker = trial_module.TrialStore(DEVICE, cache_dir=tmp_path / ".sys_cache")
    tracker.record_successful_transcription(20.0)  # establish the file store first

    class BrokenWinreg:
        HKEY_CURRENT_USER = object()
        KEY_READ = 1
        KEY_WRITE = 2
        REG_SZ = 1

        def OpenKey(self, _root, _path, _options, _access):
            raise OSError("registry hive unavailable")

    monkeypatch.setattr(trial_module, "winreg", BrokenWinreg())
    assert tracker.get_used_count() == 1
    assert tracker.get_remaining() == 2


def test_tampered_registry_value_fails_closed(tmp_path, monkeypatch):
    """A corrupt/tampered registry value must fail closed, never reset the trial."""
    import security.trial_tracker as trial_module

    reg = _fresh_registry()
    reg.values.setdefault(trial_module.TrialStore.REGISTRY_PATH, {})[
        trial_module.TrialStore.REGISTRY_VALUE
    ] = "not-valid-base64!!"
    monkeypatch.setattr(trial_module, "winreg", reg)

    tracker = trial_module.TrialStore(DEVICE, cache_dir=tmp_path / ".sys_cache")
    with pytest.raises(trial_module.TrialStateCorrupt):
        tracker.get_used_count()


def test_valid_device_registry_and_file_remain_consistent(tmp_path, monkeypatch):
    """Same device across file and registry: trial proceeds normally, state preserved."""
    import security.trial_tracker as trial_module

    reg = _fresh_registry()
    tracker = trial_module.TrialStore(DEVICE, cache_dir=tmp_path / ".sys_cache")
    tracker.record_successful_transcription(20.0)
    encoded = tracker.state_file.read_text(encoding="ascii").strip()
    reg.values.setdefault(trial_module.TrialStore.REGISTRY_PATH, {})[
        trial_module.TrialStore.REGISTRY_VALUE
    ] = encoded
    monkeypatch.setattr(trial_module, "winreg", reg)

    assert tracker.get_used_count() == 1
    assert tracker.get_remaining() == 2
    assert tracker.record_successful_transcription(30.0) == 1
    assert tracker.get_used_count() == 2
