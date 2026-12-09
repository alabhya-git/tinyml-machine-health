# One-time setup + full pipeline (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Firmware   # also install PlatformIO + build
param([switch]$Firmware)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = $null
foreach ($cand in @("py -3.13", "py -3.12", "py -3.11", "python")) {
    try {
        $v = & cmd /c "$cand -c ""import sys; print('%d.%d' % sys.version_info[:2])""" 2>$null
        if ($v -and [version]$v -ge [version]"3.11" -and [version]$v -le [version]"3.13") { $py = $cand; break }
    } catch {}
}
if (-not $py) { throw "Python 3.11-3.13 not found. Install from python.org (tick 'Add to PATH')." }
Write-Host "Using $py"

if (-not (Test-Path .venv)) { & cmd /c "$py -m venv .venv" }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

if ($Firmware) {
    $penv = Join-Path $env:USERPROFILE ".platformio\penv"
    if (-not (Test-Path "$penv\Scripts\pio.exe")) {
        & cmd /c "$py -m venv ""$penv"""
        & "$penv\Scripts\python.exe" -m pip install platformio
    }
    & .\.venv\Scripts\python.exe scripts\run_pipeline.py --firmware
} else {
    & .\.venv\Scripts\python.exe scripts\run_pipeline.py
}
if ($LASTEXITCODE -ne 0) { throw "pipeline failed" }
Write-Host "`nSetup complete. Start the demo with:  powershell -ExecutionPolicy Bypass -File demo.ps1"
