[CmdletBinding()]
param([string]$DateUtc)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Missing .venv; follow docs/WINDOWS_LOCAL_SETUP.md.' }
Set-Location $root
if (-not $DateUtc) { $DateUtc = [DateTime]::UtcNow.AddDays(-1).ToString('yyyy-MM-dd') }
& $python -m research_lab report --date $DateUtc
if ($LASTEXITCODE -ne 0) { throw "Report command failed with exit code $LASTEXITCODE" }
