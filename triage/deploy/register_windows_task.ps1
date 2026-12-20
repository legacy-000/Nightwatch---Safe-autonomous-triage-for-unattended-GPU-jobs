# Registers two per-user scheduled tasks. Nothing is created unless you run it; preview first with -WhatIf.
#
#   TriageWatch    starts the watcher at logon, restarts it if it dies (every minute, up to 999 times),
#                  runs on battery, wakes the PC to run if it was asleep when a trigger fired.
#   TriageDeadman  every 10 minutes checks the watcher's heartbeat and pages if it is stale or its pages
#                  are not being delivered. (It runs on the same PC, so it cannot notice the whole PC being
#                  off or asleep: for that, run `triage.inbox check` from another machine.)
#
# No secrets are stored in the task: the watcher reads NVIDIA_API_KEY / NIM_MODEL / TRIAGE_WEBHOOK_URL from
# your Windows USER environment variables when it starts.
#
#   preview:    powershell -File triage\deploy\register_windows_task.ps1 -Root C:\triage_jobs -WhatIf
#   register:   powershell -File triage\deploy\register_windows_task.ps1 -Root C:\triage_jobs
#   with fixes: add -Execute (default is dry run: it investigates and pages but changes no files)
#   remove:     powershell -File triage\deploy\register_windows_task.ps1 -Unregister
[CmdletBinding(SupportsShouldProcess = $true)]
param(
  [string]$Root = "C:\triage_jobs",
  [string]$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
  [string]$Python = "python",
  [switch]$Execute,
  [switch]$Unregister
)
$names = @("TriageWatch", "TriageDeadman")
if ($Unregister) {
  foreach ($n in $names) { if ($PSCmdlet.ShouldProcess($n, "Unregister-ScheduledTask")) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue } }
  return
}
$py = (Get-Command $Python -ErrorAction Stop).Source
$execFlag = if ($Execute) { " --execute" } else { "" }
$watchArgs = "-X utf8 -m triage.watch --root `"$Root`" --interval 600$execFlag --notify-cmd `"$py -m triage.notify_webhook`""
$deadArgs  = "-X utf8 -m triage.inbox check --root `"$Root`" --max-age 1800 --notify-cmd `"$py -m triage.notify_webhook`""

$common = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
  -WakeToRun -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
  -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

$watch = New-ScheduledTaskAction -Execute $py -Argument $watchArgs -WorkingDirectory $RepoDir
$dead  = New-ScheduledTaskAction -Execute $py -Argument $deadArgs  -WorkingDirectory $RepoDir
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$every10 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 10)

if ($PSCmdlet.ShouldProcess("TriageWatch", "Register: $py $watchArgs")) {
  New-Item -ItemType Directory -Force -Path $Root | Out-Null
  Register-ScheduledTask -TaskName "TriageWatch" -Action $watch -Trigger $atLogon -Settings $common `
    -Description "LLM triage watcher with safety gate (dry run unless -Execute)" -Force | Out-Null
}
if ($PSCmdlet.ShouldProcess("TriageDeadman", "Register: $py $deadArgs")) {
  Register-ScheduledTask -TaskName "TriageDeadman" -Action $dead -Trigger $every10 -Settings $common `
    -Description "Pages if the triage watcher heartbeat is stale" -Force | Out-Null
}
Write-Host "Registered. Start now with: Start-ScheduledTask -TaskName TriageWatch"
