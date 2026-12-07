# The teaching (scripts/teach_local.py, tools/pg_teach.py) on the RX 6600 under a guard.
# The run does not start when the card is in use. When another program takes memory on
# the card, a STOP file is written: the tool saves its state after the step in flight and
# ends. The run is killed when it has not ended $GraceSeconds after a STOP, when it spills
# out of the card, or past $Minutes + $CutAfterMinutes.
# usage: teach_guarded.ps1 -Repo <checkout> -Out <teaching dir> -Start <fresh.pt> -Minutes 120 [-Steps <n>] [-Overlay <wheel folder>]
param(
    [Parameter(Mandatory = $true)][string]$Repo,       # the checkout whose code runs
    [Parameter(Mandatory = $true)][string]$Out,        # the teaching's directory
    [Parameter(Mandatory = $true)][string]$Start,      # the network it starts from
    [double]$Minutes = 120,
    [int]$Steps = 0,              # stop after this many steps (0: the minutes alone)
    [double]$SaveMinutes = 30,    # the state is saved this often
    [string]$Lr = '1e-4',
    [int]$Warmup = 100,
    [int]$Seed = 20261204,
    [int]$Streams = 4,
    [int]$ChunkGames = 64,
    [int]$GroupDecisions = 8192,  # decisions a group holds at most: what bounds the card's memory
    [int]$FirstRound = 609,
    [int]$LastRound = 1027,
    [string]$Run = 'C:\Users\momom2\wesnoth_runs\simple_loop',
    [string]$Overlay = '',        # a folder whose Rust wheel is read ahead of the venv's (PYTHONPATH)
    [int]$CutAfterMinutes = 30,   # past the tool's own limit: the tool ends at the first step after $Minutes
    [int]$BusyAboveMB = 2600,     # the card's use at the start past which nothing is launched
    [int]$IntruderMB = 1000,      # another program's rise past which the run is stopped
    [int]$MineMaxMB = 6200,       # my own holding past which the run is killed (the card has 8,176 MB)
    [int]$SpillMB = 400,          # my own holding outside the card (shared memory) past which it is killed
    [int]$GraceSeconds = 600      # a step in flight ends within this of a STOP (four of the longest game-sides: about 8 minutes)
)
$ErrorActionPreference = 'Stop'
$python = 'C:\Users\momom2\venvs\wesnoth_rocm\Scripts\python.exe'
$luid = '0x6c0cd486'
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out 'console.log'
$err = Join-Path $Out 'console.err.log'

function Read-Card {
    $by = @{}
    $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    foreach ($s in $samples) {
        if ($s.InstanceName -like "*$luid*" -and $s.InstanceName -match '^pid_(\d+)_') {
            $by[[int]$Matches[1]] = [double]$s.CookedValue / 1MB
        }
    }
    $total = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples |
        Where-Object { $_.InstanceName -like "*$luid*" } | Measure-Object CookedValue -Sum).Sum / 1MB
    $shared = @{}
    foreach ($s in (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples) {
        if ($s.InstanceName -like "*$luid*" -and $s.InstanceName -match '^pid_(\d+)_') {
            $shared[[int]$Matches[1]] = [double]$s.CookedValue / 1MB
        }
    }
    return @{ by = $by; total = $total; shared = $shared }
}

$before = Read-Card
"card in use before the run: {0:N0} MB" -f $before.total
if ($before.total -gt $BusyAboveMB) {
    "NOT STARTED: the card is in use ({0:N0} MB)" -f $before.total
    exit 2
}
if (Test-Path (Join-Path $Out 'STOP')) { 'NOT STARTED: a STOP file stands in the teaching''s directory'; exit 2 }

$env:HIP_VISIBLE_DEVICES = '1'
if ($Overlay) { $env:PYTHONPATH = $Overlay }
$pyArgs = @('-u', (Join-Path $Repo 'scripts\teach_local.py'), '--keep-awake', '--',
    '--start', $Start, '--run', $Run, '--rounds', "$FirstRound", "$LastRound", '--out', $Out,
    '--lr', $Lr, '--warmup', "$Warmup", '--seed', "$Seed", '--streams', "$Streams", '--chunk-games', "$ChunkGames", '--group-decisions', "$GroupDecisions",
    '--device', 'cuda', '--fp16', '--packed-trunk', '--workers', '3', '--minutes', "$Minutes", '--steps', "$Steps",
    '--save-minutes', "$SaveMinutes")
"command: $python $($pyArgs -join ' ')"
$p = Start-Process -FilePath $python -ArgumentList $pyArgs -WorkingDirectory $Repo -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError $err
$null = $p.Handle                 # without it Windows PowerShell 5.1 does not keep the exit code
$started = Get-Date
$verdict = 'finished'
$asked = $null
$peakMine = 0.0
while (-not $p.HasExited) {
    Start-Sleep -Seconds 5
    $mine = @($p.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { [int]$_.ProcessId })
    $now = Read-Card
    $kill = $null
    foreach ($procId in $now.by.Keys) {
        if ($mine -contains $procId) { if ($now.by[$procId] -gt $peakMine) { $peakMine = $now.by[$procId] }; continue }
        $was = 0.0
        if ($before.by.ContainsKey($procId)) { $was = $before.by[$procId] }
        if (($now.by[$procId] - $was) -gt $IntruderMB -and -not $asked) {
            $verdict = "STOPPED: another program took {0:N0} MB of the card" -f ($now.by[$procId] - $was)
            Set-Content -Path (Join-Path $Out 'STOP') -Value $verdict -Encoding utf8
            $asked = Get-Date
        }
    }
    if ($asked -and ((Get-Date) - $asked).TotalSeconds -gt $GraceSeconds) { $kill = "$verdict; not ended $GraceSeconds s after its STOP: killed" }
    if (((Get-Date) - $started).TotalMinutes -gt ($Minutes + $CutAfterMinutes)) { $kill = "KILLED: past $($Minutes + $CutAfterMinutes) minutes" }
    $spill = 0.0
    foreach ($procId in $mine) { if ($now.shared.ContainsKey($procId) -and $now.shared[$procId] -gt $spill) { $spill = $now.shared[$procId] } }
    if ($spill -gt $SpillMB) { $kill = "KILLED: my process spilled {0:N0} MB out of the card, holding {1:N0} MB on it" -f $spill, $peakMine }
    if ($peakMine -gt $MineMaxMB) { $kill = "KILLED: my process reached {0:N0} MB of the card" -f $peakMine }
    if ($kill) {
        $verdict = $kill
        & taskkill /PID $p.Id /T /F | Out-Null
        break
    }
}
$p.WaitForExit()
"verdict: $verdict after {0:N0} s, exit {1}; my process's dedicated memory peaked at {2:N0} MB (the counter's reading)" -f ((Get-Date) - $started).TotalSeconds, $p.ExitCode, $peakMine
$after = Read-Card
"card in use after the run: {0:N0} MB" -f $after.total
"--- stdout (tail)"
Get-Content $log -Tail 6
"--- stderr (tail)"
Get-Content $err -Tail 12
