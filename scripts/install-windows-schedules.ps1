[CmdletBinding()]
param([string]$DailyReportTime = '08:00')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$worker = Join-Path $PSScriptRoot 'start-local-worker.ps1'
$report = Join-Path $PSScriptRoot 'write-daily-report.ps1'
if (-not (Test-Path (Join-Path $root '.venv\Scripts\python.exe'))) { throw 'Create .venv first.' }
$parsedTime = [DateTime]::ParseExact($DailyReportTime, 'HH:mm', [Globalization.CultureInfo]::InvariantCulture)
$who = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $who -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
$workerAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $worker) -WorkingDirectory $root
$reportAction = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $report) -WorkingDirectory $root
Register-ScheduledTask -TaskName 'RealTimeLLM-Worker' -Action $workerAction -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $who) -Principal $principal -Settings $settings -Description 'Research lab local queue worker; no cloud fallback' -Force | Out-Null
Register-ScheduledTask -TaskName 'RealTimeLLM-DailyReport' -Action $reportAction -Trigger (New-ScheduledTaskTrigger -Daily -At $parsedTime) -Principal $principal -Settings $settings -Description 'Generate previous UTC day research report at local scheduled time' -Force | Out-Null
Write-Host "Created RealTimeLLM-Worker (at logon) and RealTimeLLM-DailyReport ($DailyReportTime local)."
Write-Host 'They run only when this Windows account is signed in; the computer must be awake.'
