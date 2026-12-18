# Pause A (README.md in this folder): its runner started detached through WMI with a hidden
# window, from this worktree, so that no caller's time limit can end it mid-part (a runner
# killed on Windows leaves its tools on the card unwatched). Its console goes beside --out,
# which must be empty. Wait for <out>\ENDED (its exit status and why); CARD_DONE comes first.
# Refuses while a runner of the pause lives.
param([string]$Out = 'C:\Users\momom2\wesnoth_runs\pause_a_20261218')
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$script = 'training\metrics\pause_a_20261218\run_pause_a.py'
$live = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -like 'python*' -and $_.CommandLine -like '*run_pause_a.py*' }
if ($live) { Write-Output "REFUSED: a runner of the pause is alive (pid $($live.ProcessId -join ', '))"; exit 1 }
$py = 'C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe'
$console = $Out.TrimEnd('\') + '.console.log'
$cmd = 'cmd.exe /c "set HIP_VISIBLE_DEVICES=1&& "' + $py + '" -u ' + $script + ' --out "' + $Out + '" >> "' +
    $console + '" 2>&1"'
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd; CurrentDirectory = $repo; ProcessStartupInformation = $si }
Write-Output "launched: return $($r.ReturnValue), pid $($r.ProcessId)"
Write-Output $cmd
