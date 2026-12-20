# Desktop notification for an escalation. Use as:  --notify-cmd "powershell -NoProfile -ExecutionPolicy Bypass -File triage\notify_toast.ps1"
# Reads the escalation JSON from stdin. Exits non-zero if it could not show anything (so the runner reports exit 4).
$raw = [Console]::In.ReadToEnd()
try {
  $r = $raw | ConvertFrom-Json
  $title = "Triage: human needed ($($r.incident_id))"
  $text = ($r.reasons -join "; ")
  if ($text.Length -gt 220) { $text = $text.Substring(0, 220) }
  Add-Type -AssemblyName System.Windows.Forms
  $n = New-Object System.Windows.Forms.NotifyIcon
  $n.Icon = [System.Drawing.SystemIcons]::Warning
  $n.Visible = $true
  $n.BalloonTipTitle = $title
  $n.BalloonTipText = $text
  $n.ShowBalloonTip(15000)
  Start-Sleep -Seconds 4
  $n.Dispose()
  exit 0
} catch { Write-Error $_; exit 1 }
