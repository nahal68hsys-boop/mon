"""Offline trial tracking mirrored to HKCU Registry and a hidden AppData file.

On Windows, state is protected with the current-user DPAPI. This makes copied
state blobs unusable by another Windows user/machine. It is tamper-resistant,
not tamper-proof: an offline administrator can delete both stores or roll back
system snapshots. The application fails closed if every existing copy is corrupt.
"""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

import config
from security.hwid import get_device_id

try:
    import winreg
except ImportError:  # pragma: no cover - exercised on non-Windows dev machines
    winreg = None


class TrialError(RuntimeError):
    """Base trial enforcement error."""


class TrialLimitReached(TrialError):
    """The free trial's file allowance is exhausted."""


class TrialFileTooLong(TrialError):
    """The input exceeds the maximum trial duration."""


class TrialStateCorrupt(TrialError):
    """Existing trial records cannot be authenticated."""


class DeviceIdMismatch(TrialStateCorrupt):
    """Trial state is bound to a different device ID."""


class TrialStore:
    REGISTRY_PATH = r"Software\BanglaTranscriberPro"
    REGISTRY_VALUE = "TrialStateV1"
    DEFAULT_RESERVATION_TTL_SECONDS = 1800.0

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    def __init__(
        self,
        device_id: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        reservation_ttl_seconds: float = DEFAULT_RESERVATION_TTL_SECONDS,
    ) -> None:
        self.device_id = (device_id or get_device_id()).strip().upper()
        self.cache_dir = Path(cache_dir or config.TRIAL_CACHE_DIR)
        self.state_file = self.cache_dir / ".trial_state"
        self.lock_file = self.cache_dir / ".trial_state.lock"
        ttl = float(reservation_ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("reservation_ttl_seconds must be positive and finite.")
        self.reservation_ttl_seconds = ttl
        self._lock = threading.RLock()
        self._portable_salt = b"BanglaTranscriberPro/trial-state/v1"

    def _dpapi_protect(self, plaintext: bytes) -> bytes:
        if os.name == "nt":
            crypt32 = ctypes.windll.crypt32
            kernel32 = ctypes.windll.kernel32
            source_buffer = ctypes.create_string_buffer(plaintext)
            source = self._DATA_BLOB(len(plaintext), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_byte)))
            output = self._DATA_BLOB()
            crypt32.CryptProtectData.argtypes = [
                ctypes.POINTER(self._DATA_BLOB), wintypes.LPCWSTR,
                ctypes.POINTER(self._DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
                wintypes.DWORD, ctypes.POINTER(self._DATA_BLOB),
            ]
            crypt32.CryptProtectData.restype = wintypes.BOOL
            ok = crypt32.CryptProtectData(
                ctypes.byref(source), "BanglaTranscriberPro Trial State", None, None, None, 0x1,
                ctypes.byref(output),
            )
            if not ok:
                raise TrialError(f"Windows DPAPI encryption failed (error {ctypes.windll.kernel32.GetLastError()}).")
            try:
                return ctypes.string_at(output.pbData, output.cbData)
            finally:
                local_free = kernel32.LocalFree
                local_free.argtypes = [ctypes.c_void_p]
                local_free.restype = ctypes.c_void_p
                local_free(ctypes.cast(output.pbData, ctypes.c_void_p))
        # Development/test fallback. Production Windows builds use DPAPI.
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=self._portable_salt, iterations=250_000)
        key = kdf.derive(self.device_id.encode("utf-8"))
        nonce = os.urandom(12)
        return b"P1" + nonce + AESGCM(key).encrypt(nonce, plaintext, self.device_id.encode("utf-8"))

    def _dpapi_unprotect(self, ciphertext: bytes) -> bytes:
        if os.name == "nt":
            crypt32 = ctypes.windll.crypt32
            kernel32 = ctypes.windll.kernel32
            source_buffer = ctypes.create_string_buffer(ciphertext)
            source = self._DATA_BLOB(len(ciphertext), ctypes.cast(source_buffer, ctypes.POINTER(ctypes.c_byte)))
            output = self._DATA_BLOB()
            description = wintypes.LPWSTR()
            crypt32.CryptUnprotectData.argtypes = [
                ctypes.POINTER(self._DATA_BLOB), ctypes.POINTER(wintypes.LPWSTR),
                ctypes.POINTER(self._DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
                wintypes.DWORD, ctypes.POINTER(self._DATA_BLOB),
            ]
            crypt32.CryptUnprotectData.restype = wintypes.BOOL
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(source), ctypes.byref(description), None, None, None, 0x1,
                ctypes.byref(output),
            )
            if not ok:
                raise TrialStateCorrupt("Windows could not authenticate the stored trial state.")
            try:
                return ctypes.string_at(output.pbData, output.cbData)
            finally:
                local_free = kernel32.LocalFree
                local_free.argtypes = [ctypes.c_void_p]
                local_free.restype = ctypes.c_void_p
                local_free(ctypes.cast(output.pbData, ctypes.c_void_p))
                if description:
                    local_free(ctypes.cast(description, ctypes.c_void_p))
        if not ciphertext.startswith(b"P1") or len(ciphertext) < 30:
            raise TrialStateCorrupt("Trial state format is invalid.")
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=self._portable_salt, iterations=250_000)
        key = kdf.derive(self.device_id.encode("utf-8"))
        nonce = ciphertext[2:14]
        try:
            return AESGCM(key).decrypt(nonce, ciphertext[14:], self.device_id.encode("utf-8"))
        except Exception as exc:
            raise TrialStateCorrupt("Trial state authentication failed.") from exc

    def _encode_state(
        self,
        used_count: int,
        reservations: dict[str, dict[str, Any]] | None = None,
        *,
        generation: int,
    ) -> bytes:
        payload = {
            "version": 2,
            "device_id": self.device_id,
            "used_count": int(used_count),
            "reservations": dict(reservations or {}),
            "generation": int(generation),
            "updated_at": int(time.time()),
        }
        return self._dpapi_protect(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def _decode_state(self, blob: bytes) -> tuple[int, dict[str, dict[str, Any]], int]:
        try:
            payload: dict[str, Any] = json.loads(self._dpapi_unprotect(blob).decode("utf-8"))
            version = payload.get("version")
            if version not in (1, 2) or payload.get("device_id") != self.device_id:
                raise DeviceIdMismatch("Trial state is bound to another device or version.")
            count = payload.get("used_count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0 or count > config.TRIAL_MAX_FILES:
                raise TrialStateCorrupt("Trial counter value is invalid.")
            raw_reservations = payload.get("reservations")
            if raw_reservations is None:
                reservations: dict[str, dict[str, Any]] = {}
            elif not isinstance(raw_reservations, dict):
                raise TrialStateCorrupt("Trial reservation table is invalid.")
            else:
                reservations = {}
                for res_id, entry in raw_reservations.items():
                    if not isinstance(res_id, str) or not res_id.strip() or not isinstance(entry, dict):
                        raise TrialStateCorrupt("Trial reservation entry is invalid.")
                    created_at = entry.get("created_at")
                    expires_at = entry.get("expires_at")
                    duration = entry.get("duration")
                    if (
                        isinstance(created_at, bool) or not isinstance(created_at, (int, float)) or not math.isfinite(created_at)
                        or isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or not math.isfinite(expires_at)
                        or isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0
                    ):
                        raise TrialStateCorrupt("Trial reservation metadata is invalid.")
                    reservations[res_id] = {
                        "created_at": float(created_at),
                        "expires_at": float(expires_at),
                        "pid": int(entry.get("pid", 0)) if not isinstance(entry.get("pid", 0), bool) else 0,
                        "duration": float(duration),
                    }
            if count + len(reservations) > config.TRIAL_MAX_FILES:
                raise TrialStateCorrupt("Trial reservation count exceeds allowance.")
            # Version 1 records predate versioned mirroring. Treat them as
            # generation zero so they can be migrated without discarding use.
            generation = payload.get("generation", 0) if version == 2 else 0
            if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
                raise TrialStateCorrupt("Trial state generation is invalid.")
            return count, reservations, generation
        except TrialStateCorrupt:
            raise
        except Exception as exc:
            raise TrialStateCorrupt("Trial state could not be decoded.") from exc

    def _read_file(self) -> tuple[bool, tuple[int, dict[str, dict[str, Any]], int] | None]:
        if not self.state_file.exists():
            return False, None
        try:
            encoded = self.state_file.read_text(encoding="ascii").strip()
            return True, self._decode_state(base64.b64decode(encoded, validate=True))
        except Exception:
            return True, None

    def _read_registry(self) -> tuple[bool, tuple[int, dict[str, dict[str, Any]], int] | None]:
        if winreg is None:
            return False, None
        try:
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, self.REGISTRY_PATH, 0, winreg.KEY_READ)
        except FileNotFoundError:
            return False, None
        except OSError:
            return True, None
        try:
            with key:
                try:
                    encoded, value_type = winreg.QueryValueEx(key, self.REGISTRY_VALUE)
                except FileNotFoundError:
                    return True, None
            if value_type != winreg.REG_SZ:
                return True, None
            return True, self._decode_state(base64.b64decode(encoded, validate=True))
        except TrialStateCorrupt:
            # A device-ID mismatch, version mismatch, or tampered registry record
            # must fail closed: it is never treated as an absent/first-run record.
            raise
        except Exception:
            return True, None

    def _write_file(self, encoded: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.cache_dir, 0o700)
        except OSError:
            pass
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(encoded, encoding="ascii")
        os.replace(temporary, self.state_file)
        if os.name == "nt":
            try:
                set_attributes = ctypes.windll.kernel32.SetFileAttributesW
                set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
                set_attributes.restype = wintypes.BOOL
                set_attributes(str(self.cache_dir), 0x02 | 0x04)
                set_attributes(str(self.state_file), 0x02 | 0x04)
            except Exception:
                pass

    def _write_registry(self, encoded: str) -> None:
        if winreg is None:
            return
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, self.REGISTRY_PATH, 0, winreg.KEY_WRITE) as key:
            winreg.SetValueEx(key, self.REGISTRY_VALUE, 0, winreg.REG_SZ, encoded)

    def _persist(
        self,
        used_count: int,
        reservations: dict[str, dict[str, Any]] | None,
        *,
        generation: int,
    ) -> None:
        """Persist a versioned snapshot to AppData and the Registry.

        Either store is sufficient to preserve the latest state if the other
        store is temporarily unavailable. A monotonically increasing
        generation ensures that a stale mirror cannot resurrect a released
        reservation or roll back a committed usage count.
        """
        encoded = base64.b64encode(
            self._encode_state(used_count, reservations, generation=generation)
        ).decode("ascii")
        successes = 0
        errors: list[str] = []
        try:
            self._write_file(encoded)
            successes += 1
        except Exception as exc:
            errors.append(f"AppData: {exc}")
        try:
            self._write_registry(encoded)
            if winreg is not None:
                successes += 1
        except Exception as exc:
            errors.append(f"Registry: {exc}")
        if successes == 0:
            details = "; ".join(errors) or "no trial store is available"
            raise TrialError(f"Could not persist trial state to any store: {details}")
        # If one store was unavailable, the next state read selects the newer
        # generation and retries synchronizing the mirror. Do not report a
        # completed commit as failed after one durable copy recorded it.

    @contextmanager
    def _interprocess_lock(self):
        """Serialize trial reads/writes across multiple running app processes."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_file.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _prune_expired(
        reservations: dict[str, dict[str, Any]],
        now: float,
    ) -> tuple[dict[str, dict[str, Any]], bool]:
        active = {
            res_id: entry
            for res_id, entry in reservations.items()
            if float(entry.get("expires_at", 0.0)) > now
        }
        return active, len(active) != len(reservations)

    def _load_state_unlocked(
        self,
        now: float | None = None,
    ) -> tuple[int, dict[str, dict[str, Any]], int, bool]:
        current_time = time.time() if now is None else float(now)
        file_exists, file_state = self._read_file()
        registry_exists, registry_state = self._read_registry()
        records_exist = file_exists or registry_exists
        valid_states = [state for state in (file_state, registry_state) if state is not None]
        if records_exist and not valid_states:
            raise TrialStateCorrupt("All stored trial records are invalid. Trial has been locked.")

        if not valid_states:
            used_count, reservations, generation = 0, {}, 0
            dirty = False
        elif len(valid_states) == 1:
            used_count, raw_reservations, generation = valid_states[0]
            reservations = dict(raw_reservations)
            dirty = (
                file_state is None and (file_exists or registry_state is not None)
            ) or (
                winreg is not None and registry_state is None and (registry_exists or file_state is not None)
            )
        else:
            # A higher generation is always the newer complete snapshot. Do
            # not union reservations from older copies: doing so could bring
            # back a reservation that was already released in the newer copy.
            f_used, f_res, f_generation = file_state
            r_used, r_res, r_generation = registry_state
            if f_generation > r_generation:
                used_count, reservations, generation = f_used, dict(f_res), f_generation
            elif r_generation > f_generation:
                used_count, reservations, generation = r_used, dict(r_res), r_generation
            elif f_used == r_used and f_res == r_res:
                used_count, reservations, generation = f_used, dict(f_res), f_generation
            elif f_generation == 0 and r_generation == 0:
                # Conservative migration for legacy version-1 mirrors.
                used_count = max(f_used, r_used)
                reservations = dict(f_res)
                reservations.update(r_res)
                if used_count + len(reservations) > config.TRIAL_MAX_FILES:
                    raise TrialStateCorrupt("Legacy trial records conflict beyond the trial allowance.")
                generation = 0
            else:
                raise TrialStateCorrupt("Mirrored trial records conflict at the same generation.")
            dirty = (
                f_generation != r_generation
                or f_used != r_used
                or f_res != r_res
                or (winreg is not None and (not file_exists or not registry_exists))
            )

        reservations, expired_pruned = self._prune_expired(reservations, current_time)
        dirty = dirty or expired_pruned
        return used_count, reservations, generation, dirty

    def _reconcile_unlocked(self) -> tuple[int, dict[str, dict[str, Any]]]:
        used_count, reservations, generation, dirty = self._load_state_unlocked()
        if dirty:
            self._persist(used_count, reservations, generation=generation + 1)
        return used_count, reservations

    def get_used_count(self) -> int:
        with self._lock, self._interprocess_lock():
            used_count, _ = self._reconcile_unlocked()
            return used_count

    def get_active_reservation_count(self) -> int:
        with self._lock, self._interprocess_lock():
            _, reservations = self._reconcile_unlocked()
            return len(reservations)

    def get_remaining(self) -> int:
        with self._lock, self._interprocess_lock():
            used_count, reservations = self._reconcile_unlocked()
            return max(0, config.TRIAL_MAX_FILES - used_count - len(reservations))

    @staticmethod
    def _validate_duration(duration_seconds: float) -> None:
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise TrialError("The audio file has no readable duration.")
        if duration_seconds > config.TRIAL_MAX_SECONDS_PER_FILE:
            raise TrialFileTooLong("Free trial is limited to audio files of 3 minutes or less.")

    def ensure_eligible(self, duration_seconds: float) -> None:
        self._validate_duration(duration_seconds)
        if self.get_remaining() <= 0:
            raise TrialLimitReached("The free trial is finished. Activate a Pro lifetime license to continue.")

    def reserve(self, duration_seconds: float, *, ttl_seconds: float | None = None) -> str:
        """Atomically reserve one trial slot before transcription inference begins."""
        self._validate_duration(duration_seconds)
        ttl = self.reservation_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be positive and finite.")
        with self._lock, self._interprocess_lock():
            now = time.time()
            used_count, reservations, generation, dirty = self._load_state_unlocked(now)
            if used_count + len(reservations) >= config.TRIAL_MAX_FILES:
                if dirty:
                    self._persist(used_count, reservations, generation=generation + 1)
                raise TrialLimitReached("The free trial is finished. Activate a Pro lifetime license to continue.")
            reservation_id = str(uuid.uuid4())
            reservations[reservation_id] = {
                "created_at": now,
                "expires_at": now + ttl,
                "pid": int(os.getpid()),
                "duration": float(duration_seconds),
            }
            self._persist(used_count, reservations, generation=generation + 1)
            return reservation_id

    def renew(self, reservation_id: str, *, ttl_seconds: float | None = None) -> bool:
        """Extend a live reservation while a long download or inference is running."""
        if not reservation_id or not isinstance(reservation_id, str):
            raise TrialError("Trial reservation ID is invalid.")
        ttl = self.reservation_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be positive and finite.")
        with self._lock, self._interprocess_lock():
            now = time.time()
            used_count, reservations, generation, _ = self._load_state_unlocked(now)
            entry = reservations.get(reservation_id)
            if entry is None:
                raise TrialError("Trial reservation is missing or expired.")
            entry["expires_at"] = now + ttl
            self._persist(used_count, reservations, generation=generation + 1)
            return True

    def commit(self, reservation_id: str) -> int:
        """Convert an active reservation into a committed trial usage and return remaining slots."""
        if not reservation_id or not isinstance(reservation_id, str):
            raise TrialError("Trial reservation ID is invalid.")
        with self._lock, self._interprocess_lock():
            now = time.time()
            used_count, reservations, generation, _ = self._load_state_unlocked(now)
            if reservation_id not in reservations:
                raise TrialError("Trial reservation is missing or expired.")
            if used_count >= config.TRIAL_MAX_FILES:
                raise TrialLimitReached("The free trial is finished. Activate a Pro lifetime license to continue.")
            reservations.pop(reservation_id)
            new_count = used_count + 1
            self._persist(new_count, reservations, generation=generation + 1)
            return max(0, config.TRIAL_MAX_FILES - new_count - len(reservations))

    def release(self, reservation_id: str) -> bool:
        """Release an uncommitted reservation after failure or cancellation."""
        if not reservation_id or not isinstance(reservation_id, str):
            return False
        with self._lock, self._interprocess_lock():
            now = time.time()
            used_count, reservations, generation, dirty = self._load_state_unlocked(now)
            removed = reservations.pop(reservation_id, None) is not None
            if removed or dirty:
                self._persist(used_count, reservations, generation=generation + 1)
            return removed

    def record_successful_transcription(self, duration_seconds: float) -> int:
        """Atomically reserve and commit one trial transcription; return remaining slots."""
        # reserve() and commit() each acquire the process lock. Do not wrap
        # them in another _interprocess_lock(): Windows msvcrt/flock locks are
        # not re-entrant across separately opened file handles and would
        # deadlock the calling process.
        reservation_id = self.reserve(duration_seconds)
        try:
            return self.commit(reservation_id)
        except Exception:
            try:
                self.release(reservation_id)
            except Exception:
                # Any unreleased reservation remains bounded by its expiry.
                pass
            raise
