import base64
import json
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import config
import security.license_manager as license_module
from security.license_manager import (
    LicenseConfigurationError,
    LicenseManager,
    LicenseVerificationError,
    _b64url_encode,
    create_license_key,
    verify_license_key,
    verify_license_key_for_testing,
)


def _public_b64(private_key):
    raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    return base64.b64encode(raw).decode("ascii")


def _sign_custom_payload(payload: dict, private_key: Ed25519PrivateKey) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = private_key.sign(raw)
    return f"BTP1.{_b64url_encode(raw)}.{_b64url_encode(sig)}"


def test_license_key_is_device_bound_and_signature_valid():
    private_key = Ed25519PrivateKey.generate()
    public = _public_b64(private_key)
    key = create_license_key("BTP-ABCD-1234-EF90", private_key)
    payload = verify_license_key_for_testing(key, "BTP-ABCD-1234-EF90", public_key_b64=public)
    assert payload["edition"] == "PRO_LIFETIME"
    assert payload["expires_at"] is None
    with pytest.raises(LicenseVerificationError, match="different device"):
        verify_license_key_for_testing(key, "BTP-ABCD-1234-EF91", public_key_b64=public)


def test_license_tampering_and_invalid_signatures_are_rejected():
    private_key = Ed25519PrivateKey.generate()
    other_private_key = Ed25519PrivateKey.generate()
    public = _public_b64(private_key)
    key = create_license_key("BTP-ABCD-1234-EF90", private_key)
    prefix, payload_b64, signature_b64 = key.split(".")

    # Modified payload
    tampered_payload = f"{prefix}.{payload_b64[:-1]}A.{signature_b64}"
    with pytest.raises(LicenseVerificationError):
        verify_license_key_for_testing(tampered_payload, "BTP-ABCD-1234-EF90", public_key_b64=public)

    # Signed by a different private key
    wrong_signer_key = create_license_key("BTP-ABCD-1234-EF90", other_private_key)
    with pytest.raises(LicenseVerificationError, match="signature is invalid"):
        verify_license_key_for_testing(wrong_signer_key, "BTP-ABCD-1234-EF90", public_key_b64=public)

    # Truncated signature
    short_sig = f"{prefix}.{payload_b64}.{_b64url_encode(b'short')}"
    with pytest.raises(LicenseVerificationError, match="signature is invalid"):
        verify_license_key_for_testing(short_sig, "BTP-ABCD-1234-EF90", public_key_b64=public)


def test_wrong_product_edition_and_expiration_are_rejected():
    private_key = Ed25519PrivateKey.generate()
    public = _public_b64(private_key)
    now = int(time.time())

    wrong_product = _sign_custom_payload({
        "product": "OTHER_PRODUCT",
        "edition": "PRO_LIFETIME",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-1",
        "issued_at": now,
        "expires_at": None,
        "version": 1,
    }, private_key)
    with pytest.raises(LicenseVerificationError, match="different product"):
        verify_license_key_for_testing(wrong_product, "BTP-ABCD-1234-EF90", public_key_b64=public)

    wrong_edition = _sign_custom_payload({
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "FREE_TRIAL",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-1",
        "issued_at": now,
        "expires_at": None,
        "version": 1,
    }, private_key)
    with pytest.raises(LicenseVerificationError, match="different product or edition"):
        verify_license_key_for_testing(wrong_edition, "BTP-ABCD-1234-EF90", public_key_b64=public)

    expired = _sign_custom_payload({
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "PRO_LIFETIME",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-1",
        "issued_at": now - 200,
        "expires_at": now - 10,
        "version": 1,
    }, private_key)
    with pytest.raises(LicenseVerificationError, match="expired"):
        verify_license_key_for_testing(expired, "BTP-ABCD-1234-EF90", public_key_b64=public)

    valid_dated = _sign_custom_payload({
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "PRO_LIFETIME",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-1",
        "issued_at": now,
        "expires_at": now + 3600,
        "version": 1,
    }, private_key)
    assert verify_license_key_for_testing(valid_dated, "BTP-ABCD-1234-EF90", public_key_b64=public)["license_id"] == "lic-1"


def test_placeholder_public_key_and_malformed_payload_are_rejected():
    private_key = Ed25519PrivateKey.generate()
    public = _public_b64(private_key)
    key = create_license_key("BTP-ABCD-1234-EF90", private_key)
    with pytest.raises(LicenseConfigurationError, match="not configured"):
        verify_license_key_for_testing(key, "BTP-ABCD-1234-EF90", public_key_b64="PASTE_BASE64_PUBLIC_KEY_HERE")

    bad_issue_date = _sign_custom_payload({
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "PRO_LIFETIME",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-1",
        "issued_at": True,
        "expires_at": None,
        "version": 1,
    }, private_key)
    with pytest.raises(LicenseVerificationError, match="issue date"):
        verify_license_key_for_testing(bad_issue_date, "BTP-ABCD-1234-EF90", public_key_b64=public)

    non_json = b"not-json"
    non_json_key = f"BTP1.{_b64url_encode(non_json)}.{_b64url_encode(private_key.sign(non_json))}"
    with pytest.raises(LicenseVerificationError, match="valid JSON"):
        verify_license_key_for_testing(non_json_key, "BTP-ABCD-1234-EF90", public_key_b64=public)

    incomplete = _sign_custom_payload({"product": config.LICENSE_PRODUCT_ID}, private_key)
    with pytest.raises(LicenseVerificationError, match="incomplete"):
        verify_license_key_for_testing(incomplete, "BTP-ABCD-1234-EF90", public_key_b64=public)

    boolean_version = _sign_custom_payload({
        "product": config.LICENSE_PRODUCT_ID,
        "edition": "PRO_LIFETIME",
        "device_id": "BTP-ABCD-1234-EF90",
        "license_id": "lic-bool-version",
        "issued_at": int(time.time()),
        "expires_at": None,
        "version": True,
    }, private_key)
    with pytest.raises(LicenseVerificationError, match="version is unsupported"):
        verify_license_key_for_testing(boolean_version, "BTP-ABCD-1234-EF90", public_key_b64=public)


def test_runtime_public_key_override_attempts_are_blocked(tmp_path, monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    attacker_public = _public_b64(private_key)
    key = create_license_key("BTP-ABCD-1234-EF90", private_key)

    # 1. Production verifier must reject runtime public_key_b64 keyword argument.
    with pytest.raises(TypeError):
        verify_license_key(key, "BTP-ABCD-1234-EF90", public_key_b64=attacker_public)  # type: ignore[call-arg]

    # 2. Setting the legacy env var or mutating config at runtime cannot alter the trust anchor.
    monkeypatch.setenv("BTP_LICENSE_PUBLIC_KEY_B64", attacker_public)
    monkeypatch.setattr(config, "LICENSE_PUBLIC_KEY_B64", attacker_public)

    # 3. Calling the isolated test helper also must not alter production verification.
    assert verify_license_key_for_testing(key, "BTP-ABCD-1234-EF90", public_key_b64=attacker_public)["device_id"] == "BTP-ABCD-1234-EF90"

    embedded = license_module._EMBEDDED_PUBLIC_KEY_B64
    if embedded == "PASTE_BASE64_PUBLIC_KEY_HERE" or not embedded:
        with pytest.raises(LicenseConfigurationError):
            verify_license_key(key, "BTP-ABCD-1234-EF90")
    else:
        with pytest.raises(LicenseVerificationError):
            verify_license_key(key, "BTP-ABCD-1234-EF90")

    manager = LicenseManager(tmp_path / "license.json")
    with pytest.raises((LicenseConfigurationError, LicenseVerificationError)):
        manager.activate(key, "BTP-ABCD-1234-EF90")
    assert not manager.get_status("BTP-ABCD-1234-EF90").activated


def test_production_license_manager_uses_only_the_frozen_embedded_anchor(tmp_path, monkeypatch):
    trusted_private = Ed25519PrivateKey.generate()
    attacker_private = Ed25519PrivateKey.generate()
    trusted_public = _public_b64(trusted_private)
    attacker_public = _public_b64(attacker_private)
    trusted_license = create_license_key("BTP-ABCD-1234-EF90", trusted_private)
    attacker_license = create_license_key("BTP-ABCD-1234-EF90", attacker_private)

    monkeypatch.setattr(license_module, "_EMBEDDED_PUBLIC_KEY_B64", trusted_public)
    monkeypatch.setenv("BTP_LICENSE_PUBLIC_KEY_B64", attacker_public)
    monkeypatch.setattr(config, "LICENSE_PUBLIC_KEY_B64", attacker_public)

    manager = LicenseManager(tmp_path / "license.json")
    assert manager.activate(trusted_license, "BTP-ABCD-1234-EF90").activated
    assert manager.get_status("BTP-ABCD-1234-EF90").activated
    with pytest.raises(LicenseVerificationError, match="signature is invalid"):
        verify_license_key(attacker_license, "BTP-ABCD-1234-EF90")
