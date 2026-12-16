# Runs fault_stages.py for the runs named, one after the other, each in a fresh process.
# Stops at the first run that fails, runs too long or resets the display: the runs after it are not run.
# The training must be stopped already; nothing is run beside a program of the user's that is working on the card.
param([Parameter(Mandatory = $true)][string[]]$Runs, [int]$Groups = 1, [string]$Checkpoint = '', [string]$Tag = '',
      [string]$Out = "$env:USERPROFILE\wesnoth_runs\wait_cause_20261216\staged_walk",
      [string]$Python = "$env:USERPROFILE\venvs\wesnoth_rocm\Scripts\python.exe")
# `powershell -File` passes a list as one word, commas and all: split it here.
$Runs = @($Runs | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$S = $PSScriptRoot
$out = $Out
New-Item -ItemType Directory -Force $out | Out-Null
$log = "$out\run.log"
function Write-Note($t) { "$(Get-Date -Format 'HH:mm:ss') $t" | Out-File -FilePath $log -Append -Encoding utf8 }
function Get-ResetCount($since) {
    @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; Id = 4101; StartTime = $since } -ErrorAction SilentlyContinue).Count
}
function Get-OthersMb {
    # The card is the adapter that holds the most dedicated memory (scripts/gpu_yield.py: the
    # integrated adapter holds 512 MB at most). What python holds on it is not the others'.
    $all = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
    $card = $all | Where-Object { $_.Path -match 'gpu adapter memory' } | Sort-Object CookedValue -Descending | Select-Object -First 1
    if (-not $card -or $card.InstanceName -notmatch 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys') { throw 'no adapter read' }
    $luid = $Matches[1]
    $s = $all | Where-Object { $_.InstanceName -match $luid }
    $adapter = $card.CookedValue / 1MB
    $python = 0
    foreach ($x in ($s | Where-Object { $_.Path -match 'gpu process memory' })) {
        if ($x.InstanceName -match 'pid_(\d+)_') {
            $p = Get-Process -Id ([int]$Matches[1]) -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -eq 'python') { $python += $x.CookedValue / 1MB }
        }
    }
    [int]($adapter - $python)
}
$py = $Python
$names = 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY', 'ROC_ACTIVE_WAIT_TIMEOUT', 'HIP_LAUNCH_BLOCKING'
# name = (stage, the laws' operations, the runtime's settings)
$table = @{
    'ref'  = @(7, $true,  @{ AMD_SERIALIZE_KERNEL = '3' })   # the walk as the run has it: every launch waits
    'refP' = @(7, $false, @{ AMD_SERIALIZE_KERNEL = '3' })
    's0'   = @(0, $false, @{ })
    's0L'  = @(0, $true,  @{ })
    's1L'  = @(1, $true,  @{ })
    's2L'  = @(2, $true,  @{ })
    's3L'  = @(3, $true,  @{ })
    's4L'  = @(4, $true,  @{ })
    's5L'  = @(5, $true,  @{ })
    's6L'  = @(6, $true,  @{ })
    's7L'  = @(7, $true,  @{ })
    's7'   = @(7, $false, @{ })
}
$env:HIP_VISIBLE_DEVICES = '1'
Remove-Item "$out\done" -ErrorAction SilentlyContinue -Confirm:$false
foreach ($run in $Runs) {
    if (-not $table.ContainsKey($run)) { Write-Note "$run`: not a run this script knows"; break }
    $tools = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'chain_20261207|teach_legs_local|teach_local|pg_teach|match_local|wait_bench|pass_time|async_hazard|fault_stages' })
    if ($tools.Count -gt 0) { Write-Note "$run`: a tool is alive on the card: nothing is run"; break }
    try { $others = Get-OthersMb } catch { $others = -1 }
    if ($others -lt 0 -or $others -ge 3600) { Write-Note "$run`: the other programs hold $others MB of the card (3,600 and above: a program of the user's): nothing is run"; break }
    $stage, $laws, $settings = $table[$run]
    foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
    foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
    $label = "$run$Tag"
    $json = "$out\$label.json"
    Remove-Item $json -ErrorAction SilentlyContinue -Confirm:$false
    $began = Get-Date
    $arguments = "`"$S\fault_stages.py`" --stage $stage --groups $Groups --label $label --out `"$json`""
    if ($laws) { $arguments += ' --laws' }
    if ($Checkpoint) { $arguments += " --checkpoint `"$Checkpoint`"" }
    $p = Start-Process -FilePath $py -ArgumentList $arguments -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out\$label.log" -RedirectStandardError "$out\$label.err"
    $handle = $p.Handle          # kept, or Windows PowerShell loses the exit code
    Write-Note "$label`: started, process $($p.Id), stage $stage, laws $laws, others on the card $others MB"
    if ($p.WaitForExit(10 * 60 * 1000)) { $exit = $p.ExitCode }
    else {
        & taskkill /PID $p.Id /T /F | Out-Null
        $exit = 'none (ended after 10 minutes)'
    }
    $resets = Get-ResetCount $began
    Write-Note "$label`: exit $exit, display resets $resets, $([int]((Get-Date) - $began).TotalSeconds) s"
    if ("$exit" -ne '0' -or $resets -ne 0) { Write-Note 'stopping here: the runs after it are not run'; break }
}
foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
'done' | Out-File "$out\done" -Encoding ascii
