# Registers (or replaces) the Windows scheduled task "GasStorageNowcastDaily".
#   powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1 [-Time 17:00]
# Runs scripts\daily.py every day at -Time (local), as the current user, only while
# logged on (so git uses your normal GitHub credentials). If the PC was off or asleep
# at that time, it runs as soon as it's back.
# Remove with:  Unregister-ScheduledTask -TaskName GasStorageNowcastDaily -Confirm:$false
param([string]$Time = "17:00")

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "scripts\daily.py"
if (-not (Test-Path $python)) { throw "No virtualenv python at $python" }

$action = New-ScheduledTaskAction -Execute $python -Argument "`"$script`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable
Register-ScheduledTask -TaskName "GasStorageNowcastDaily" -Action $action -Trigger $trigger `
    -Settings $settings -Description "Gas storage nowcast: data, check, nowcast, ensemble, commit outputs" -Force |
    Out-Null
Get-ScheduledTask -TaskName "GasStorageNowcastDaily" | Get-ScheduledTaskInfo |
    Select-Object TaskName, NextRunTime
