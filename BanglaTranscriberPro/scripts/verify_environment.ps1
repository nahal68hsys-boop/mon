# scripts/verify_environment.ps1
# Verifies the Windows build environment is ready before running build_windows.ps1.
# Run: .\scripts\verify_environment.ps1
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$errors = @()
$warnings = @()

function Check-Command($name, $cmd) {
    if (Get-Command $cmd -ErrorAction SilentlyContinue) {
        Write-Host "OK: $name found ($cmd)"
    } else {
        $errors += "Missing: $name ($cmd not on PATH)"
        Write-Host "FAIL: $name not found ($cmd)" -ForegroundColor Red
    }
}

Write-Host "=== BanglaTranscriberPro environment verification ===" -ForegroundColor Cyan

# Python 3.11 x64
$python = Get-Command python -ErrorAction SilentlyContinue
if ($python) {
    $version = & $python.Source -c "import sys,struct; print(f'{sys.version_info.major}.{sys.version_info.minor}|{struct.calcsize(''P'')*8}')"
    $ver, $arch = $version -split '\|'
    Write-Host "OK: Python $ver ($arch-bit)"
    if ($ver -notlike "3.11*") { $warnings += "Path 3 targets Python 3.11; detected $ver" }
    if ($arch -ne "64") { $errors += "Python must be 64-bit; detected $arch-bit" }
} else {
    $errors += "Missing: python on PATH"
    Write-Host "FAIL: python not found" -ForegroundColor Red
}

# Git
Check-Command "Git" "git"

# PowerShell 7
if (Get-Command pwsh -ErrorAction SilentlyContinue) { Write-Host "OK: PowerShell 7 (pwsh) found" }
else { $warnings += "PowerShell 7 (pwsh) not on PATH; scripts require pwsh" }

# FFmpeg (genuine x64, not the Chocolatey shim stub)
$ffmpeg = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
if (-not $ffmpeg) { $ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue }
if ($ffmpeg) {
    $source = $ffmpeg.Source
    $lower = $source.ToLower()
    if ($lower.Contains("chocolatey\bin\")) {
        $errors += "FFmpeg resolves to a Chocolatey shim stub ($source). Use the genuine package binary from chocolatey\lib\ffmpeg\tools\bin\ffmpeg.exe."
        Write-Host "FAIL: FFmpeg is a Chocolatey shim stub ($source)" -ForegroundColor Red
    } else {
        Write-Host "OK: FFmpeg at $source (not a chocolatey/bin shim stub)"
        & ffmpeg -version | Select-Object -First 1
        if ($LASTEXITCODE -ne 0) { $errors += "FFmpeg binary does not run (ffmpeg -version failed)" }
    }
} else {
    $errors += "Missing: ffmpeg on PATH (run scripts/setup_environment.ps1)"
    Write-Host "FAIL: ffmpeg not found" -ForegroundColor Red
}

# PyInstaller
if (& .\.venv\Scripts\python.exe -c "import PyInstaller; print(PyInstaller.__version__)" 2>$null) {
    Write-Host "OK: PyInstaller installed in .venv"
} else {
    $errors += "Missing: PyInstaller in .venv (pip install -r requirements-dev.txt)"
    Write-Host "FAIL: PyInstaller not installed" -ForegroundColor Red
}

# Inno Setup 6 (ISCC.exe)
$iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue
$isccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe"
)
$isccPath = $iscc
if (-not $isccPath) { $isccPath = ($isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1) }
if ($isccPath) { Write-Host "OK: Inno Setup 6 ISCC.exe at $isccPath" }
else { $errors += "Missing: Inno Setup 6 ISCC.exe (run scripts/setup_environment.ps1)"; Write-Host "FAIL: Inno Setup 6 not found" -ForegroundColor Red }

# .venv + dev dependencies
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $errors += "Missing: .venv (run scripts/setup_environment.ps1)"
    Write-Host "FAIL: .venv not found" -ForegroundColor Red
} else {
    & .\.venv\Scripts\python.exe -m pip check >$null 2>$null
    if ($LASTEXITCODE -ne 0) { $warnings += "pip check reported dependency conflicts" }
    Write-Host "OK: .venv present"
}

# Required source files
$required = @(
    "main.py","config.py","model_catalog.json","core/model_manager.py","core/transcriber.py",
    "core/audio_processor.py","security/trial_tracker.py","ui/main_window.py","build_exe.py",
    "installer/BanglaTranscriberPro.iss",".github/workflows/windows-build.yml"
)
$missing = @()
foreach ($f in $required) { if (-not (Test-Path $f)) { $missing += $f } }
if ($missing.Count -eq 0) { Write-Host "OK: All required source files present" }
else { $errors += "Missing source files: $($missing -join ', ')"; Write-Host "FAIL: missing source files" -ForegroundColor Red }

Write-Host ""
if ($errors.Count -gt 0) {
    Write-Host "ENVIRONMENT VERIFICATION: FAILED" -ForegroundColor Red
    $errors | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}
Write-Host "ENVIRONMENT VERIFICATION: PASS" -ForegroundColor Green
if ($warnings.Count -gt 0) {
    Write-Host "Warnings:" -ForegroundColor Yellow
    $warnings | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
}
exit 0
