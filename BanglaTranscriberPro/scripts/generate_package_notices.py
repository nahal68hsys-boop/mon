"""Generate a package/version/license table for the current release environment."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "THIRD_PARTY_PACKAGES.md"


def main() -> int:
    executable = shutil.which("pip-licenses")
    if not executable:
        print("pip-licenses is not installed. Run: pip install pip-licenses", file=sys.stderr)
        return 2
    result = subprocess.run(
        [executable, "--format=markdown", "--with-urls"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        return result.returncode
    OUTPUT.write_text(
        "# Release environment: Python package notices\n\n"
        "Generated from the exact installed build environment. This inventory "
        "does not replace review of each license text or model/FFmpeg obligations.\n\n"
        + result.stdout,
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
