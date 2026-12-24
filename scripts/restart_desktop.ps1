# restart_desktop.ps1: restart the desktop from a session that works alone, so that it comes back
# with nobody at the keyboard (user ruling 2026-12-16; docs/new_machine.md, step 9).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\restart_desktop.ps1            # checks only
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\restart_desktop.ps1 -Restart   # arms, restarts
#
# What brings things back after the restart:
# - Windows signs the user in again by itself and locks the session, when the restart was ordered
#   while they were signed in (automatic restart sign-on; `shutdown /g` is the documented way to ask).
# - The run's own task starts the training at that sign-in.
# - The Claude app does not start at sign-in. A RunOnce entry opens it once (Windows deletes the
#   entry as it runs it); the app then runs the scheduled task the session left as its wake-up.
# It refuses when one of these would not hold, and says which. The programs that are open are
# closed without being asked, as a forced restart does.
#
# It also refuses while a leg of the teaching, or a pass of the loop, runs with its launches not
# waiting (the file LEG_OPEN in the run's directory, scripts/unwaited.py): a restart then is an end
# no runner saw, and the next start puts the launches' wait back for good (LAUNCH_WAIT). Stop the
# run with a STOP file first, wait for its tool to end, and remove the STOP file. -EvenMidLeg
# restarts anyway, for a tool that hangs.
param([switch]$Restart,
      [int]$DelaySeconds = 30,
      [string]$RunTask = 'Wesnoth AI - restart training at sign-in',
      [string[]]$StopFiles = @("$env:USERPROFILE\wesnoth_runs\large_network\teaching\STOP",
                               "$env:USERPROFILE\wesnoth_runs\large_network\loop\STOP",
                               "$env:USERPROFILE\wesnoth_runs\simple_loop\STOP"),
      [switch]$NoApp,
      [switch]$EvenMidLeg)
$SESSION_PAUSE = 'Paused by the session'        # how a session's own STOP file begins
$RUN_ONCE = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce'
$RUN_ONCE_NAME = 'WesnothAIOpenClaude'
$problems = @()
$notes = @()

# 1. The sign-in. Windows signs in again only where automatic restart sign-on is not switched off.
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$policy = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System' -ErrorAction SilentlyContinue).DisableAutomaticRestartSignOn
$optOut = (Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\UserARSO\$sid" -ErrorAction SilentlyContinue).OptOut
if ($policy -eq 1) { $problems += 'signing in again after a restart is disabled by policy: the machine would wait at the sign-in screen' }
elseif ($optOut -eq 1) { $problems += 'the account has switched off signing in again after a restart (Settings, Accounts, Sign-in options): the machine would wait at the sign-in screen' }
if ((Get-CimInstance Win32_ComputerSystem).PartOfDomain) { $problems += 'the machine is joined to a domain, where a restart ordered by hand does not sign in again' }

# 2. The training. Its task starts it at the sign-in; a STOP file keeps it stopped.
$task = Get-ScheduledTask -TaskName $RunTask -ErrorAction SilentlyContinue
if (-not $task) { $problems += "no scheduled task '$RunTask': the training would not start again" }
elseif ($task.State -eq 'Disabled') { $problems += "the scheduled task '$RunTask' is disabled: the training would not start again" }
foreach ($f in $StopFiles) {
    $dir = Split-Path $f
    if ((Test-Path (Join-Path $dir 'LEG_OPEN')) -and -not (Test-Path (Join-Path $dir 'LAUNCH_WAIT'))) {
        $why = "a tool runs with its launches not waiting ($dir\LEG_OPEN): a restart now puts the launches' wait back for good (LAUNCH_WAIT)"
        if ($EvenMidLeg) { $notes += $why }
        else { $problems += "$why. Stop the run with a STOP file, wait for its tool to end, remove the STOP file, then restart (-EvenMidLeg restarts anyway)" }
    }
    if (-not (Test-Path $f)) { continue }
    $first = "$(Get-Content $f -TotalCount 1)"
    if ($first.TrimStart([char]0xFEFF).StartsWith($SESSION_PAUSE)) { $problems += "the session's own STOP file would keep the run stopped after the restart: $f" }
    else { $notes += "a STOP file stays, and the run stays stopped after the restart: $f ($first)" }
}

# 3. The app, for the session's wake-up.
$app = $null
if (-not $NoApp) {
    $app = Get-StartApps | Where-Object { $_.AppID -match '^Claude_.*!Claude$' } | Select-Object -First 1
    if (-not $app) { $problems += 'the Claude app is not among the start menu entries: nothing would open it (-NoApp restarts without the wake-up)' }
}

foreach ($n in $notes) { Write-Output "note: $n" }
if ($problems.Count -gt 0) {
    foreach ($p in $problems) { Write-Output "refused: $p" }
    exit 1
}
$open = if ($app) { "explorer.exe shell:AppsFolder\$($app.AppID)" } else { $null }
if (-not $Restart) {
    Write-Output 'checks passed: the sign-in is not switched off, the run''s task is there, no STOP file of the session''s.'
    if ($open) { Write-Output "-Restart would write the RunOnce entry '$RUN_ONCE_NAME' ($open)" }
    Write-Output "-Restart would run: shutdown /g /f /t $DelaySeconds"
    exit 0
}
if ($open) {
    if (-not (Test-Path $RUN_ONCE)) { New-Item -Path $RUN_ONCE | Out-Null }
    Set-ItemProperty -Path $RUN_ONCE -Name $RUN_ONCE_NAME -Value $open
}
& shutdown.exe /g /f /t $DelaySeconds /c 'Wesnoth AI: the session restarts the machine; it signs in again and the training starts again by itself.'
if ($LASTEXITCODE -ne 0) {
    if ($open) { Remove-ItemProperty -Path $RUN_ONCE -Name $RUN_ONCE_NAME -ErrorAction SilentlyContinue }
    Write-Output "refused by Windows: shutdown ended with code $LASTEXITCODE; nothing is armed"
    exit 2
}
Write-Output "restarting in $DelaySeconds s (shutdown /a cancels; then remove the RunOnce entry '$RUN_ONCE_NAME')"
