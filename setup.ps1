# Sets everything up inside this folder. Run again any time; nothing is installed system-wide.
#   .\setup.ps1              MIDI and recordings
#   .\setup.ps1 -MidiOnly    just MIDI (much smaller)
#   .\setup.ps1 -Card        also use an NVIDIA graphics card to split songs (about 3 GB more)
param([switch]$MidiOnly, [switch]$Card, [string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Write-Warning "ffmpeg isn't on your PATH. Install it first: winget install Gyan.FFmpeg" }

function New-Env($name) {
    if (-not (Test-Path "runtime\$name\Scripts\python.exe")) {
        if ($Python) { & $Python -m venv "runtime\$name" } else { py -3.12 -m venv "runtime\$name" }
        if ($LASTEXITCODE) { throw "Python 3.12 is needed: winget install Python.Python.3.12" }
    }
    return "$PSScriptRoot\runtime\$name\Scripts\python.exe"
}
function Invoke-Pip($exe) { & $exe -m pip install --disable-pip-version-check @args; if ($LASTEXITCODE) { throw "Installing failed. See the messages above." } }

$main = New-Env "main"
Invoke-Pip $main -r requirements.txt
if (-not $MidiOnly) {
    $listen = New-Env "listen"
    Invoke-Pip $listen --no-deps -r requirements-listen.txt
    Invoke-Pip $listen --no-deps basic-pitch==0.4.0
    if ($Card) {
        $gpu = New-Env "gpu"
        Invoke-Pip $gpu torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
        Invoke-Pip $gpu demucs==4.1.0
    }
}
Write-Host "Done. Double-click run.cmd to open Song Graphs."
