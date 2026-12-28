"""Windows device fingerprinting for offline license binding."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess


class HardwareIdentityError(RuntimeError):
    """Raised when a stable enough Windows hardware identity cannot be read."""


def _run_hidden(command: list[str], timeout: int = 12) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=flags,
    )
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def _extract_first_uuid(output: str) -> str:
    for line in output.splitlines():
        candidate = line.strip()
        if (
            re.fullmatch(r"[0-9A-Fa-f-]{16,64}", candidate)
            and candidate.lower() not in {
                "uuid", "none", "unknown", "00000000-0000-0000-0000-000000000000"
            }
            and not re.fullmatch(r"[Ff-]+", candidate)
        ):
            return candidate.upper()
    return ""


def _get_system_uuid() -> str:
    # PowerShell works on supported Windows versions where WMIC is deprecated.
    try:
        powershell = _run_hidden([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "(Get-CimInstance -ClassName Win32_ComputerSystemProduct).UUID",
        ])
    except (OSError, subprocess.SubprocessError):
        powershell = ""
    value = _extract_first_uuid(powershell)
    if value:
        return value
    try:
        wmic = _run_hidden(["wmic", "csproduct", "get", "uuid"])
    except (FileNotFoundError, subprocess.SubprocessError):
        wmic = ""
    value = _extract_first_uuid(wmic)
    if value:
        return value
    raise HardwareIdentityError(
        "Could not read the system UUID. Run BanglaTranscriber Pro on a supported Windows PC."
    )


def _get_processor_id() -> str:
    try:
        output = _run_hidden([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "(Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1 -ExpandProperty ProcessorId)",
        ])
    except (OSError, subprocess.SubprocessError):
        output = ""
    value = re.sub(r"[^0-9A-Fa-f]", "", output).upper()
    if not value or set(value) <= {"0"}:
        raise HardwareIdentityError("Could not read a valid processor ID.")
    return value


def get_device_id() -> str:
    """Return a privacy-preserving ID; raw hardware identifiers are never stored."""
    if os.name != "nt":
        raise HardwareIdentityError("Device ID generation is supported on Windows only.")
    system_uuid = _get_system_uuid()
    processor_id = _get_processor_id()
    digest = hashlib.sha256(f"BTP|{system_uuid}|{processor_id}".encode("utf-8")).hexdigest().upper()
    short = digest[:12]
    return f"BTP-{short[:4]}-{short[4:8]}-{short[8:12]}"
