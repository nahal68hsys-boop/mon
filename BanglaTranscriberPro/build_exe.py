"""Build the Windows onedir executable after running tests and checks."""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def _run(command: list[str], cwd: Path) -> int:
    print("\n> " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, check=False).returncode


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _is_pe64_executable(path: Path) -> bool:
    """True if *path* looks like a Windows PE32+ (x64) executable."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            dos_header = handle.read(64)
    except OSError:
        return False
    if len(dos_header) < 64 or dos_header[:2] != b"MZ":
        return False
    pe_offset = struct.unpack_from("<I", dos_header, 0x3C)[0]
    if pe_offset < 64 or pe_offset + 24 > file_size:
        return False
    try:
        with path.open("rb") as handle:
            handle.seek(pe_offset)
            if handle.read(4) != b"PE\x00\x00":
                return False
            handle.seek(pe_offset + 24)
            magic = struct.unpack_from("<H", handle.read(2))[0]
    except OSError:
        return False
    # 0x20B = PE32+ (x64). 0x10B = PE32 (x86) is not acceptable for this build.
    return magic == 0x20B


def _ffmpeg_version_output(path: Path) -> str | None:
    """Run *path* -version; return its text if it genuinely identifies as FFmpeg."""
    try:
        completed = subprocess.run(
            [str(path), "-version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = (completed.stdout or completed.stderr or "")
    return output if "ffmpeg version" in output.lower() else None


def _is_chocolatey_shim(path: Path) -> bool:
    """Heuristic: *path* is a Chocolatey shim stub under chocolatey's bin dir.

    Chocolatey shim stubs live directly under ``chocolatey/bin/``; the genuine
    package binaries live under ``chocolatey/lib/<pkg>/tools/...`` and must not
    be rejected merely because their path contains the word "chocolatey".
    """
    parts = [part.lower() for part in path.resolve().parts]
    try:
        choco_idx = parts.index("chocolatey")
    except ValueError:
        return False
    following = parts[choco_idx + 1:]
    # A shim stub is chocolatey/bin/<name>.exe  (exactly two segments below chocolatey).
    return (
        len(following) == 2
        and following[0] == "bin"
        and following[1].endswith(".exe")
    )


def _chocolatey_ffmpeg_candidates() -> list[Path]:
    """Locate genuine FFmpeg binaries inside a Chocolatey package install dir.

    Chocolatey places shim stubs in ``chocolatey/bin`` and the real tools under
    ``chocolatey/lib/ffmpeg/tools``. We must never copy the shim.
    """
    candidates: list[Path] = []
    choco_root = Path(os.environ.get("ChocolateyInstall", r"C:\ProgramData\chocolatey"))
    for relative in (
        "lib/ffmpeg/tools/bin/ffmpeg.exe",
        "lib/ffmpeg/tools/ffmpeg.exe",
    ):
        candidate = choco_root / relative
        if candidate.is_file():
            candidates.append(candidate)
    for pattern in ("lib/ffmpeg/tools/**/ffmpeg.exe", "lib/ffmpeg/**/ffmpeg.exe"):
        try:
            candidates.extend(choco_root.glob(pattern))
        except (OSError, RuntimeError):
            pass
    return candidates


def _validate_ffmpeg(path: Path) -> bool:
    """Return True only when *path* is a genuine, runnable FFmpeg x64 binary."""
    if not path.is_file():
        return False
    if not _is_pe64_executable(path):
        return False
    # On a Windows host the binary must actually execute and report its version.
    # On non-Windows build hosts we cannot run a Windows EXE, so PE x64 is the gate.
    if os.name == "nt":
        return _ffmpeg_version_output(path) is not None
    return True


def _ensure_ffmpeg(root: Path) -> Path:
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    bundled = assets / "ffmpeg.exe"

    # A merely-present asset is not enough: validate the bundled binary every build.
    if _validate_ffmpeg(bundled):
        print(f"Using bundled FFmpeg: {bundled}")
        return bundled
    if bundled.is_file():
        print(f"Removing invalid bundled FFmpeg asset (will not be shipped): {bundled}")
        try:
            bundled.unlink()
        except OSError:
            pass

    # Locate a genuine system FFmpeg. Never copy a Chocolatey shim stub.
    candidates: list[Path] = []
    system_ffmpeg = shutil.which("ffmpeg.exe") or shutil.which("ffmpeg")
    if system_ffmpeg:
        source = Path(system_ffmpeg).resolve()
        if not _is_chocolatey_shim(source):
            candidates.append(source)
        # If PATH only offers the shim, resolve the real package binary instead.
        candidates.extend(_chocolatey_ffmpeg_candidates())
    candidates.extend(_chocolatey_ffmpeg_candidates())

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in seen or _is_chocolatey_shim(candidate):
            continue
        seen.add(candidate)
        if _validate_ffmpeg(candidate):
            shutil.copy2(candidate, bundled)
            print(f"Copied genuine FFmpeg into build assets: {candidate}")
            return bundled

    raise FileNotFoundError(
        "FFmpeg was not found. Place a redistributable Windows x64 ffmpeg.exe in assets/ "
        "or install FFmpeg and add it to PATH. Chocolatey shim stubs are not accepted: "
        "copy the real package binary from the Chocolatey install directory. "
        "Review its LGPL/GPL build license before redistribution."
    )


def _run_tests(root: Path) -> int:
    return _run([sys.executable, "-m", "pytest", "-q"], root)


def build(root: Path, *, include_transformers: bool = False, clean: bool = True) -> int:
    if os.name != "nt":
        print("ERROR: Windows executable builds must run on Windows.", file=sys.stderr)
        return 2
    try:
        ffmpeg = _ensure_ffmpeg(root)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not (root / "model_catalog.json").is_file():
        print("ERROR: model_catalog.json is missing.", file=sys.stderr)
        return 2

    source_check = root / "scripts" / "verify_release.py"
    if source_check.is_file():
        check_result = _run([sys.executable, str(source_check)], root)
        if check_result:
            print("ERROR: Release source checks failed.", file=sys.stderr)
            return check_result

    notices_script = root / "scripts" / "generate_package_notices.py"
    if notices_script.is_file():
        notice_result = _run([sys.executable, str(notices_script)], root)
        if notice_result:
            print("ERROR: Could not generate release dependency notices.", file=sys.stderr)
            return notice_result

    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--windowed", "--onedir",
        "--name", "BanglaTranscriberPro",
        "--collect-all", "customtkinter",
        "--collect-all", "tkinterdnd2",
        "--additional-hooks-dir", str(root / "hooks"),
        "--collect-all", "faster_whisper",
        "--collect-all", "ctranslate2",
        "--collect-all", "av",
        "--collect-all", "huggingface_hub",
        "--collect-all", "docx",
        "--collect-all", "cryptography",
        "--collect-all", "platformdirs",
        "--hidden-import", "core.backends.faster_whisper_backend",
        "--hidden-import", "core.backends.transformers_asr_backend",
        "--hidden-import", "winreg",
        "--add-data", f"{root / 'assets'};assets",
        "--add-data", f"{root / 'model_catalog.json'};.",
        "--add-data", f"{root / 'THIRD_PARTY_NOTICES.md'};.",
        "--add-data", f"{root / 'README.md'};.",
        "--noupx",
    ]
    if clean:
        command.append("--clean")
    package_notices = root / "THIRD_PARTY_PACKAGES.md"
    if package_notices.is_file():
        command.extend(["--add-data", f"{package_notices};."])
    icon = root / "assets" / "icon.ico"
    if icon.is_file():
        command.extend(["--icon", str(icon)])
    version_file = root / "version_info.txt"
    if version_file.is_file():
        command.extend(["--version-file", str(version_file)])
    if include_transformers:
        import importlib.util
        missing = [name for name in ("transformers", "torch", "accelerate", "safetensors")
                   if importlib.util.find_spec(name) is None]
        if missing:
            print(
                "ERROR: --include-transformers requested but these packages are missing: "
                + ", ".join(missing)
                + ". Install requirements-transformers.txt and the CPU-only PyTorch wheel first.",
                file=sys.stderr,
            )
            return 2
        command.extend([
            "--collect-all", "transformers", "--collect-all", "torch",
            "--collect-all", "accelerate", "--collect-all", "safetensors",
        ])
    command.append("main.py")
    print(f"Using FFmpeg: {ffmpeg}")
    print("Model weights are intentionally not bundled; they are stored under LocalAppData.")
    return _run(command, root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest before packaging")
    parser.add_argument("--include-transformers", action="store_true", help="Bundle optional Transformers/PyTorch backend")
    parser.add_argument("--no-clean", action="store_true", help="Do not ask PyInstaller to clean its work cache")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    if not args.skip_tests:
        test_result = _run_tests(root)
        if test_result:
            return test_result
    return build(root, include_transformers=args.include_transformers, clean=not args.no_clean)


if __name__ == "__main__":
    raise SystemExit(main())
