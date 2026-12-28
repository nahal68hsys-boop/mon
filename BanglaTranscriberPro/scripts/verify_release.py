"""Pre-release checks for the BanglaTranscriber Pro source tree."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "main.py", "config.py", "model_catalog.json", "core/model_manager.py",
    "core/transcriber.py", "core/audio_processor.py", "core/exporter.py",
    "core/backends/base_backend.py", "security/hwid.py",
    "security/license_manager.py", "security/trial_tracker.py",
    "ui/main_window.py", "ui/activation_dialog.py", "ui/download_dialog.py",
    "ui/model_dialog.py", "build_exe.py", "hooks/hook-tkinterdnd2.py",
    "installer/BanglaTranscriberPro.iss", "PATH2_DESKTOP_UI.md",
    "PATH3_WINDOWS_RELEASE.md", "THIRD_PARTY_NOTICES.md",
    "scripts/generate_package_notices.py", "version_info.txt",
]


def main() -> int:
    errors = []
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required file: {relative}")
    catalog = ROOT / "model_catalog.json"
    try:
        data = json.loads(catalog.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or not data.get("models"):
            errors.append("model_catalog.json has an invalid schema or no models")
    except Exception as exc:
        errors.append(f"Could not parse model_catalog.json: {exc}")
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in {".venv", "build", "dist", ".git", "__pycache__"} for part in path.parts):
            continue
        if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            errors.append(f"Potential private-key file is present in source: {path.relative_to(ROOT)}")
    if errors:
        print("RELEASE CHECK: FAILED")
        print("\n".join(f"- {item}" for item in errors))
        return 1
    print("RELEASE CHECK: PASS")
    print(f"Required source files: {len(REQUIRED)}")
    print("Model catalog: valid")
    print("Private-key file scan: clean")
    print("FFmpeg: not checked here; build script validates it on Windows")
    print("License public key: must be configured before a commercial release")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
