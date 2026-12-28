# Path 3 — Windows packaging and release

## Outputs

- PyInstaller `onedir` application at `dist/BanglaTranscriberPro/`.
- Optional Inno Setup per-user installer under `release/`.
- GitHub Actions Windows x64 artifact for CI validation.

## Build sequence

```powershell
.\scripts\build_windows.ps1
```

This creates/uses `.venv`, installs the development requirements, locates a
Windows FFmpeg binary, runs tests, and invokes PyInstaller. To also compile an
installer with Inno Setup 6 installed:

```powershell
.\scripts\build_installer.ps1
```

The installer is per-user and intentionally leaves `%LOCALAPPDATA%` data in
place during uninstall. It does not bundle large model weights. Models are
retrieved into the user's model cache on demand.

## Release gates not automated here

1. Configure a real Ed25519 public key in the customer application. The private
   signing key must stay in a controlled admin environment and never enter the
   app or its build artifact.
2. Review the exact FFmpeg build's LGPL/GPL status and satisfy its redistribution
   terms. `ffmpeg -L` output is shown in CI but legal review is still required.
3. Review the license of each model repository and each downloaded weight set.
4. Test the installer on clean Windows 10 and 11 x64 machines, including first
   model download, offline transcription, audio/video conversion, activation,
   trial exhaustion, upgrade and uninstall/reinstall data retention.
5. Run real inference and memory profiling on the target 8 GB CPU-only laptop.
6. Sign the executable and installer with the publisher's code-signing
   certificate before public distribution.

The current CaaS build environment is not Windows, so it can run Python tests
and source checks but cannot produce or validate the final Windows executable.
