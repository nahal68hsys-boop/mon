"""Ed25519 offline lifetime-license signing verification and local activation."""
from __future__ import annotations

import base64
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives import serialization

import config
from security.hwid import get_device_id


class LicenseError(RuntimeError):
    """Base license error."""


class LicenseConfigurationError(LicenseError):
    """The verifier public key has not been configured."""


class LicenseVerificationError(LicenseError):
    """License signature, product, or device binding is invalid."""


@dataclass(frozen=True)
class LicenseStatus:
    activated: bool
    device_id: str
    license_id: str | None = None
    issued_at: int | None = None


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padded = value + "=" * (-len(value) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise LicenseVerificationError("Malformed license key encoding.") from exc


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def create_license_key(device_id: str, private_key: Ed25519PrivateKey) -> str:
    """Create a device-bound, non-expiring license key."""
    normalized_id = device_id.strip().upper()
    if not normalized_id.startswith("BTP-") or len(normalized_id) > 32:
        raise ValueError("Invalid Device ID format.")
    payload = {
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "PRO_LIFETIME",
        "device_id": normalized_id,
        "license_id": str(uuid.uuid4()),
        "issued_at": int(time.time()),
        "expires_at": None,
        "version": 1,
    }
    payload_bytes = _canonical_json(payload)
    signature = private_key.sign(payload_bytes)
    return f"BTP1.{_b64url_encode(payload_bytes)}.{_b64url_encode(signature)}"


# Freeze the build-time embedded public key at module import time so runtime
# environment changes or test-only helpers cannot alter the production anchor.
_EMBEDDED_PUBLIC_KEY_B64 = str(config.LICENSE_PUBLIC_KEY_B64).strip()


def _load_public_key(public_key_b64: str | None = None) -> Ed25519PublicKey:
    encoded = (_EMBEDDED_PUBLIC_KEY_B64 if public_key_b64 is None else str(public_key_b64)).strip()
    if not encoded or encoded == "PASTE_BASE64_PUBLIC_KEY_HERE":
        raise LicenseConfigurationError(
            "The Ed25519 public key is not configured. Embed the admin-generated public key "
            "in config.LICENSE_PUBLIC_KEY_B64 before building the customer application."
        )
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != 32:
            raise ValueError("Ed25519 public key must be 32 raw bytes.")
        return Ed25519PublicKey.from_public_bytes(raw)
    except Exception as exc:
        raise LicenseConfigurationError("Configured license public key is invalid.") from exc


def _verify_license_key_with_anchor(
    license_key: str,
    device_id: str | None,
    *,
    public_key: Ed25519PublicKey,
) -> dict[str, Any]:
    parts = (license_key or "").strip().split(".")
    if len(parts) != 3 or parts[0] != "BTP1":
        raise LicenseVerificationError("License key format is invalid.")
    payload_bytes = _b64url_decode(parts[1])
    signature = _b64url_decode(parts[2])
    if len(signature) != 64:
        raise LicenseVerificationError("License signature is invalid or the key was modified.")
    try:
        public_key.verify(signature, payload_bytes)
    except InvalidSignature as exc:
        raise LicenseVerificationError("License signature is invalid or the key was modified.") from exc
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LicenseVerificationError("License payload is not valid JSON.") from exc

    required = {"product", "edition", "device_id", "license_id", "issued_at", "expires_at", "version"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise LicenseVerificationError("License payload is incomplete.")
    payload_version = payload.get("version")
    if isinstance(payload_version, bool) or not isinstance(payload_version, int) or payload_version != 1:
        raise LicenseVerificationError("License payload version is unsupported.")
    if payload["product"] != config.LICENSE_PRODUCT_ID or payload["edition"] != "PRO_LIFETIME":
        raise LicenseVerificationError("This license was issued for a different product or edition.")
    if not isinstance(payload.get("device_id"), str) or not isinstance(payload.get("license_id"), str) or not payload["license_id"].strip():
        raise LicenseVerificationError("License payload identifiers are invalid.")
    expected_device = (device_id or get_device_id()).strip().upper()
    if payload["device_id"].strip().upper() != expected_device:
        raise LicenseVerificationError("This license key belongs to a different device.")
    expires_at = payload["expires_at"]
    if expires_at is not None:
        if isinstance(expires_at, bool) or not isinstance(expires_at, int):
            raise LicenseVerificationError("License expiration date is invalid.")
        if expires_at < int(time.time()):
            raise LicenseVerificationError("This license has expired.")
    issued_at = payload["issued_at"]
    if isinstance(issued_at, bool) or not isinstance(issued_at, int) or issued_at < 0 or issued_at > int(time.time()) + 300:
        raise LicenseVerificationError("License issue date is invalid.")
    if expires_at is not None and expires_at < issued_at:
        raise LicenseVerificationError("License expiration date is invalid.")
    return payload


def verify_license_key(license_key: str, device_id: str | None = None) -> dict[str, Any]:
    """Verify a license key strictly against the build-time embedded public key."""
    public_key = _load_public_key(None)
    return _verify_license_key_with_anchor(license_key, device_id, public_key=public_key)


def verify_license_key_for_testing(
    license_key: str,
    device_id: str | None = None,
    *,
    public_key_b64: str,
) -> dict[str, Any]:
    """Isolated verification helper for unit tests; never alters the production trust anchor."""
    public_key = _load_public_key(public_key_b64)
    return _verify_license_key_with_anchor(license_key, device_id, public_key=public_key)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class LicenseManager:
    def __init__(self, license_path: str | Path | None = None) -> None:
        self.license_path = Path(license_path or config.LICENSE_FILE)

    def activate(self, license_key: str, device_id: str | None = None) -> LicenseStatus:
        current_device = (device_id or get_device_id()).strip().upper()
        payload = verify_license_key(license_key, current_device)
        document = {"license_key": license_key.strip(), "activated_at": int(time.time())}
        _atomic_write(self.license_path, _canonical_json(document))
        return LicenseStatus(True, current_device, payload["license_id"], payload["issued_at"])

    def get_status(self, device_id: str | None = None) -> LicenseStatus:
        current_device = (device_id or get_device_id()).strip().upper()
        if not self.license_path.is_file():
            return LicenseStatus(False, current_device)
        try:
            document = json.loads(self.license_path.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or not isinstance(document.get("license_key"), str):
                return LicenseStatus(False, current_device)
            payload = verify_license_key(document["license_key"], current_device)
            return LicenseStatus(True, current_device, payload["license_id"], payload["issued_at"])
        except (OSError, KeyError, json.JSONDecodeError, LicenseError, TypeError, ValueError):
            return LicenseStatus(False, current_device)

    def deactivate_local(self) -> None:
        """Remove this local activation; this does not revoke the signed key."""
        self.license_path.unlink(missing_ok=True)

