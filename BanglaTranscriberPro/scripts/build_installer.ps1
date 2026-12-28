$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

& (Join-Path $PSScriptRoot "build_windows.ps1")
if ($LASTEXITCODE -ne 0) { throw "Executable build failed with exit code $LASTEXITCODE" }

$Compiler = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if (-not $Compiler) {
    $Candidates = @(
        "$env:ProgramFiles(x86)\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
    )
    $CompilerPath = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
} else {
    $CompilerPath = $Compiler.Source
}
if (-not $CompilerPath) { throw "Inno Setup 6 ISCC.exe was not found. Install Inno Setup 6 to create the installer." }

$SourceDir = Join-Path $ProjectRoot "dist\BanglaTranscriberPro"
$Script = Join-Path $ProjectRoot "installer\BanglaTranscriberPro.iss"
& $CompilerPath "/DSourceDir=$SourceDir" $Script
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed with exit code $LASTEXITCODE" }
Write-Host "Installer creation completed. Check the release folder."
