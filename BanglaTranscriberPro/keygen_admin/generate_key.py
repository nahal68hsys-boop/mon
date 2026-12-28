"""Offline Ed25519 license administration CLI.

Keypair generation:
  python keygen_admin/generate_key.py --generate-keypair \
      --private-key-out admin_private.pem --public-key-out public_key.b64

License issuance:
  python keygen_admin/generate_key.py --device-id BTP-1234-ABCD-5678 \
      --private-key admin_private.pem

The private key is encrypted with a passphrase and must never ship with the app.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.license_manager import create_license_key  # noqa: E402


def _write_private_key(path: Path, public_path: Path) -> None:
    passphrase = getpass.getpass("New private-key passphrase (minimum 12 characters): ")
    confirm = getpass.getpass("Confirm passphrase: ")
    if passphrase != confirm or len(passphrase) < 12:
        raise ValueError("Passphrases must match and contain at least 12 characters.")
    if path.exists() or public_path.exists():
        raise FileExistsError("Private/public key output already exists. Choose new paths; do not overwrite a signing key.")
    if path.resolve() == public_path.resolve():
        raise ValueError("Private-key and public-key output paths must be different.")
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(passphrase.encode("utf-8")),
    )
    public_raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(private_pem)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    public_path.parent.mkdir(parents=True, exist_ok=True)
    public_b64 = base64.b64encode(public_raw).decode("ascii")
    public_path.write_text(public_b64 + "\n", encoding="ascii")
    print(f"Private key saved: {path.resolve()}")
    print(f"Public key saved:  {public_path.resolve()}")
    print("Embed the public key file contents into config.LICENSE_PUBLIC_KEY_B64 before building.")


def _load_private_key(path: Path) -> Ed25519PrivateKey:
    passphrase = getpass.getpass("Private-key passphrase: ")
    try:
        key = serialization.load_pem_private_key(path.read_bytes(), password=passphrase.encode("utf-8"))
    except Exception as exc:
        raise ValueError("Could not load private key; check the path and passphrase.") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("The supplied private key is not Ed25519.")
    return key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-keypair", action="store_true")
    parser.add_argument("--private-key-out", type=Path, default=Path("admin_private.pem"))
    parser.add_argument("--public-key-out", type=Path, default=Path("public_key.b64"))
    parser.add_argument("--device-id")
    parser.add_argument("--private-key", type=Path)
    args = parser.parse_args()

    try:
        if args.generate_keypair:
            _write_private_key(args.private_key_out, args.public_key_out)
            print("Keep the private key offline. It is not part of the application.")
            return 0
        if not args.device_id or not args.private_key:
            parser.error("Issuance requires both --device-id and --private-key.")
        private_key = _load_private_key(args.private_key)
        print(create_license_key(args.device_id, private_key))
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
