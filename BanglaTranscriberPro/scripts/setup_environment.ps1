# scripts/setup_environment.ps1
# One-time developer environment setup for BanglaTranscriberPro (Windows).
# Run in an elevated PowerShell 7 console on Windows 10/11 x64.
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "=== BanglaTranscriberPro environment setup ===" -ForegroundColor Cyan

# 1. Python 3.11 x64
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) { throw "Python 3.11 x64 is required. Install from https://www.python.org/ and ensure `python` is on PATH." }
$version = & $python.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "Python $version detected."
if ($version -notlike "3.11*") {
    Write-Host "WARNING: Path 3 targets Python 3.11; detected $version." -ForegroundColor Yellow
}

# 2. Git
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git is required." }

# 3. Chocolatey (package manager for FFmpeg / Inno Setup)
if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
    Write-Host "Chocolatey not found. Installing Chocolatey..." -ForegroundColor Cyan
    Set-ExecutionPolicy Bypass -Scope Process -Force
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072
    iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
    refreshenv
}
if (-not (Get-Command choco -ErrorAction SilentlyContinue)) { throw "Chocolatey installation failed." }

# 4. FFmpeg (genuine Windows x64 binary; never the shim stub)
choco install ffmpeg --no-progress -y
if ($LASTEXITCODE -ne 0) { throw "FFmpeg installation via Chocolatey failed." }

# 5. Inno Setup 6 (ISCC.exe) for the installer
choco install innosetup --no-progress -y
if ($LASTEXITCODE -ne 0) { throw "Inno Setup 6 installation via Chocolatey failed." }

# 6. Python virtual environment + dependencies
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python virtual environment." }
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

Write-Host "=== Environment setup complete ===" -ForegroundColor Green
Write-Host "Next: .\scripts\verify_environment.ps1"
