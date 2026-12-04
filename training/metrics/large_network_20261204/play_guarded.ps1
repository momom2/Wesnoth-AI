# One timing run of the gradient pass on the RX 6600, with a guard: the run
# does not start when the card is in use, and it is stopped as soon as another
# program takes memory on the card (the card is the user's when they want it).
# This copy times the loop's play (tools/run_elo_batch.py, the loop's flags) instead of the pass.
# usage: play_guarded.ps1 -Checkpoint <random_*.pt> -Tag <name> -Jobs <n> -Games <n> -MaxMinutes <n>
param(
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$Repo = 'C:\Users\momom2\Desktop\perso\projects\wesnoth_ai',   # the checkout whose code runs
    [int]$Jobs = 96,              # games in flight (the loop's)
    [int]$Games = 102,            # games asked for (the loop's self-play share of a round)
    [string]$BudgetMin = '3',     # the play's own budget (the loop's)
    [int]$MaxBatch = 0,           # positions a forward at most (0: the tool's default, the games in flight)
    [int]$MaxMinutes = 20,
    [int]$BusyAboveMB = 2600,     # the card's use at the start past which nothing is launched
    [int]$IntruderMB = 1000,      # another program's rise past which the run is stopped
    [int]$MineMaxMB = 6200,       # my own holding past which the run is stopped (the card has 8,176 MB)
    [int]$SpillMB = 400           # my own holding outside the card (shared memory) past which it is stopped
)
$ErrorActionPreference = 'Stop'
$dir = 'C:\Users\momom2\wesnoth_runs\large_network_timing'
$python = 'C:\Users\momom2\venvs\wesnoth_rocm\Scripts\python.exe'
$luid = '0x6c0cd486'
$log = Join-Path $dir "$Tag.log"
$err = Join-Path $dir "$Tag.err.log"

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

$sha = (Get-FileHash 'C:\Users\momom2\wesnoth_runs\simple_loop\round_1026\pi.pt' -Algorithm SHA256).Hash.ToLower()
$env:HIP_VISIBLE_DEVICES = '1'
$env:AMD_SERIALIZE_KERNEL = '3'
$outdir = Join-Path $dir "play_$Tag"
$ckpt = Join-Path $dir $Checkpoint
$pyArgs = @('-u', 'tools/run_elo_batch.py', '--label-a', 'ra', '--spec-a', $ckpt, '--memory-a', '64',
    '--label-b', 'rb', '--spec-b', $ckpt, '--memory-b', '64', '--mcts-sims', '0',
    '--raw-temperature-a', '1', '--raw-temperature-b', '1', '--log-decisions', '--outdir', $outdir,
    '--games', "$Games", '--max-extra-games', '0', '--seed-base', '900000000',
    '--persistent-workers', '--shared-inference', '--no-infer-compile', '--device', 'cuda', '--infer-fp16',
    '--inference-pipelined', '--min-free-mb', '300', '--inference-timeline-s', '30',
    '--jobs', "$Jobs", '--worker-games', '8', '--time-budget-min', $BudgetMin)
if ($MaxBatch -gt 0) { $pyArgs += @('--inference-max-batch', "$MaxBatch") }
$p = Start-Process -FilePath $python -ArgumentList $pyArgs -WorkingDirectory $repo -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError $err
$mine = @($p.Id)
$started = Get-Date
$verdict = 'finished'
$peakMine = 0.0
while (-not $p.HasExited) {
    Start-Sleep -Seconds 3
    # The tool's whole tree: the server is a grandchild.
    $all = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    $mine = @($p.Id)
    for ($depth = 0; $depth -lt 6; $depth++) {
        $mine += @($all | Where-Object { ($mine -contains [int]$_.ParentProcessId) -and ($mine -notcontains [int]$_.ProcessId) } | ForEach-Object { [int]$_.ProcessId })
    }
    $now = Read-Card
    foreach ($procId in $now.by.Keys) {
        if ($mine -contains $procId) { if ($now.by[$procId] -gt $peakMine) { $peakMine = $now.by[$procId] }; continue }
        $was = 0.0
        if ($before.by.ContainsKey($procId)) { $was = $before.by[$procId] }
        if (($now.by[$procId] - $was) -gt $IntruderMB) {
            $verdict = "STOPPED: another program took {0:N0} MB of the card" -f ($now.by[$procId] - $was)
        }
    }
    if (((Get-Date) - $started).TotalMinutes -gt $MaxMinutes) { $verdict = "STOPPED: past $MaxMinutes minutes" }
    $spill = 0.0
    foreach ($procId in $mine) { if ($now.shared.ContainsKey($procId) -and $now.shared[$procId] -gt $spill) { $spill = $now.shared[$procId] } }
    if ($spill -gt $SpillMB) { $verdict = "STOPPED: my process spilled {0:N0} MB out of the card, holding {1:N0} MB on it" -f $spill, $peakMine }
    if ($peakMine -gt $MineMaxMB) { $verdict = "STOPPED: my process reached {0:N0} MB of the card" -f $peakMine }
    if ($verdict -ne 'finished') {
        & taskkill /PID $p.Id /T /F | Out-Null
        break
    }
}
$p.WaitForExit()
"verdict: $verdict after {0:N0} s; my process's dedicated memory peaked at {1:N0} MB (the counter's reading)" -f ((Get-Date) - $started).TotalSeconds, $peakMine
$after = Read-Card
"card in use after the run: {0:N0} MB" -f $after.total
"--- the server's lines"
Get-Content $log, $err | Select-String 'inference server .* requests in' | ForEach-Object { $_.Line.Substring(0, [Math]::Min(1600, $_.Line.Length)) }
"--- the last lines"
Get-Content $err -Tail 4 | ForEach-Object { $_.Substring(0, [Math]::Min(300, $_.Length)) }
Get-Content $log -Tail 4 | ForEach-Object { $_.Substring(0, [Math]::Min(300, $_.Length)) }
