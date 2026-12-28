$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python virtual environment." }
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip." }
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "Could not install development requirements." }
& .\.venv\Scripts\python.exe scripts/verify_release.py
if ($LASTEXITCODE -ne 0) { throw "Release source checks failed." }
& .\.venv\Scripts\python.exe scripts/generate_package_notices.py
if ($LASTEXITCODE -ne 0) { throw "Could not generate package license inventory." }

# --- Genuine FFmpeg sourcing (never copy the Chocolatey shim stub) -----------
# Chocolatey shim stubs live under chocolatey/bin/ and depend on Chocolatey
# being installed on the target machine. The genuine binary lives under
# chocolatey/lib/ffmpeg/tools/bin/ffmpeg.exe. Copy only that one.
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "assets") | Out-Null
$chocoInstall = if ($env:ChocolateyInstall) { $env:ChocolateyInstall } else { "C:\ProgramData\chocolatey" }
$candidates = @(
    "$chocoInstall\lib\ffmpeg\tools\bin\ffmpeg.exe",
    "$chocoInstall\lib\ffmpeg\tools\ffmpeg.exe"
)
$candidates += (Get-ChildItem -Path "$chocoInstall\lib\ffmpeg" -Filter ffmpeg.exe -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notlike "*\chocolatey\bin*" } | Select-Object -First 1)
$ffmpeg = $null
foreach ($c in $candidates) { if (Test-Path $c) { $ffmpeg = Get-Item $c; break } }
if (-not $ffmpeg) { throw "Genuine ffmpeg.exe not found in the Chocolatey package install directory. Install ffmpeg via choco and point to the package tools directory (never the chocolatey/bin shim stub)." }
Copy-Item $ffmpeg.FullName (Join-Path $ProjectRoot "assets\ffmpeg.exe")
# Validate the copied binary on this Windows host.
& ffmpeg -version | Select-Object -First 1
if ($LASTEXITCODE -ne 0) { throw "Copied ffmpeg.exe does not run (ffmpeg -version failed)." }

& .\.venv\Scripts\python.exe build_exe.py @args
if ($LASTEXITCODE -ne 0) { throw "Windows build failed with exit code $LASTEXITCODE" }
Write-Host "Build output: $ProjectRoot\dist\BanglaTranscriberPro"
