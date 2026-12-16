# Runs async_hazard.py or order_test.py under the settings named, one after the other, each in a fresh
# process. Copies, products, additions and comparisons only: no kernel reads through an index.
# Stops at the first setting that fails, runs too long or resets the display. The training must be
# stopped already, and nothing is run beside a program of the user's that is working on the card.
param([Parameter(Mandatory = $true)][string[]]$Labels,
      [ValidateSet('async_hazard', 'order_test')][string]$Program = 'order_test',
      [string]$Out = '',
      [string]$Python = "$env:USERPROFILE\venvs\wesnoth_rocm\Scripts\python.exe")
# `powershell -File` passes a list as one word, commas and all: split it here.
$Labels = @($Labels | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$S = $PSScriptRoot
$out = $Out
if (-not $out) { $out = "$env:USERPROFILE\wesnoth_runs\wait_cause_20261216\$Program" }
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
    $python = 0
    foreach ($x in ($all | Where-Object { $_.InstanceName -match $luid -and $_.Path -match 'gpu process memory' })) {
        if ($x.InstanceName -match 'pid_(\d+)_') {
            $p = Get-Process -Id ([int]$Matches[1]) -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -eq 'python') { $python += $x.CookedValue / 1MB }
        }
    }
    [int]($card.CookedValue / 1MB - $python)
}
$names = 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY', 'PAL_DISABLE_SDMA', 'ROC_ACTIVE_WAIT_TIMEOUT', 'HIP_LAUNCH_BLOCKING'
# k3: as the run. k0: nothing waits. k0c3: launches do not wait, copies are waited for.
# k0nosdma: nothing waits, and the runtime is told not to use its copy engine.
$table = @{
    'k3'       = @{ AMD_SERIALIZE_KERNEL = '3' }
    'k0'       = @{ }
    'k0c3'     = @{ AMD_SERIALIZE_COPY = '3' }
    'k0nosdma' = @{ PAL_DISABLE_SDMA = '1' }
}
$env:HIP_VISIBLE_DEVICES = '1'
Remove-Item "$out\done" -ErrorAction SilentlyContinue -Confirm:$false
foreach ($label in $Labels) {
    if (-not $table.ContainsKey($label)) { Write-Note "$label`: not a setting this script runs"; break }
    $tools = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'chain_20261207|teach_legs_local|teach_local|pg_teach|match_local|async_hazard|order_test|fault_stages' })
    if ($tools.Count -gt 0) { Write-Note "$label`: a tool is alive on the card: nothing is run"; break }
    try { $others = Get-OthersMb } catch { $others = -1 }
    if ($others -lt 0 -or $others -ge 3600) { Write-Note "$label`: the other programs hold $others MB of the card (3,600 and above: a program of the user's): nothing is run"; break }
    foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
    foreach ($k in $table[$label].Keys) { Set-Item "Env:$k" $table[$label][$k] }
    $json = "$out\$label.json"
    Remove-Item $json -ErrorAction SilentlyContinue -Confirm:$false
    $began = Get-Date
    $arguments = "`"$S\$Program.py`" --label $label --out `"$json`""
    $p = Start-Process -FilePath $Python -ArgumentList $arguments -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out\$label.log" -RedirectStandardError "$out\$label.err"
    $handle = $p.Handle          # kept, or Windows PowerShell loses the exit code
    Write-Note "$label`: started, process $($p.Id), others on the card $others MB"
    if ($p.WaitForExit(6 * 60 * 1000)) { $exit = $p.ExitCode }
    else {
        & taskkill /PID $p.Id /T /F | Out-Null
        $exit = 'none (ended after 6 minutes)'
    }
    $resets = Get-ResetCount $began
    Write-Note "$label`: exit $exit, display resets $resets, $([int]((Get-Date) - $began).TotalSeconds) s"
    if ("$exit" -ne '0' -or $resets -ne 0) { Write-Note 'stopping here: the next settings are not run'; break }
}
foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
'done' | Out-File "$out\done" -Encoding ascii
