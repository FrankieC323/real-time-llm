[CmdletBinding()]
param(
    [int]$PollSeconds = 30,
    [int]$RestartDelaySeconds = 20,
    [int]$LeaseSeconds = 300,
    [switch]$RunOnce
)
$ErrorActionPreference = 'Stop'
if ($PollSeconds -lt 1 -or $RestartDelaySeconds -lt 1) { throw 'Seconds must be positive' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Missing .venv. Follow docs/WINDOWS_LOCAL_SETUP.md first.' }
Set-Location $root
if (-not $env:RESEARCH_LLM_BACKEND) { $env:RESEARCH_LLM_BACKEND = 'ollama' }
if (-not $env:OLLAMA_MODEL) { $env:OLLAMA_MODEL = 'qwen2.5-coder:7b' }
Write-Host "Local research worker started (backend=$env:RESEARCH_LLM_BACKEND). Stop with Ctrl+C."
while ($true) {
    if ($RunOnce) {
        & $python -m research_lab worker --max-tasks 1 --concurrency 1 --lease-seconds $LeaseSeconds
    } else {
        & $python -m research_lab worker --forever --poll-seconds $PollSeconds --concurrency 1 --lease-seconds $LeaseSeconds
    }
    $exitCode = $LASTEXITCODE
    if ($RunOnce) { exit $exitCode }
    Write-Warning "Worker stopped (exit $exitCode); restarting in $RestartDelaySeconds seconds."
    Start-Sleep -Seconds $RestartDelaySeconds
}
