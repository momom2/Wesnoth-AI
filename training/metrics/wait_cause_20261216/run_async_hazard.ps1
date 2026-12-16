# Runs async_hazard.py under the settings named, one after the other. Copies, products and comparisons only.
# Stops at the first setting that fails, runs too long or resets the display. The training must be stopped already.
param([Parameter(Mandatory = $true)][string[]]$Labels,
      [string]$Out = "$env:USERPROFILE\wesnoth_runs\wait_cause_20261216\copy_test",
      [string]$Python = "$env:USERPROFILE\venvs\wesnoth_rocm\Scripts\python.exe")
$S = $PSScriptRoot
$out = $Out
New-Item -ItemType Directory -Force $out | Out-Null
$log = "$out\run.log"
function Write-Note($t) { "$(Get-Date -Format 'HH:mm:ss') $t" | Out-File -FilePath $log -Append -Encoding utf8 }
function Get-ResetCount($since) {
    @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; Id = 4101; StartTime = $since } -ErrorAction SilentlyContinue).Count
}
$tools = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'chain_20261207|teach_legs_local|teach_local|pg_teach|match_local|wait_bench|pass_time|async_hazard' })
if ($tools.Count -gt 0) { Write-Note 'a tool is alive on the card: nothing is run'; 'done' | Out-File "$out\done" -Encoding ascii; exit 1 }
$py = $Python
$names = 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY', 'ROC_ACTIVE_WAIT_TIMEOUT', 'HIP_LAUNCH_BLOCKING'
# k3: as the run. k0: nothing waits. k0c3: launches do not wait, copies are waited for.
$table = @{
    'k3'   = @{ AMD_SERIALIZE_KERNEL = '3' }
    'k0'   = @{ }
    'k0c3' = @{ AMD_SERIALIZE_COPY = '3' }
}
$env:HIP_VISIBLE_DEVICES = '1'
Remove-Item "$out\done" -ErrorAction SilentlyContinue -Confirm:$false
foreach ($label in $Labels) {
    if (-not $table.ContainsKey($label)) { Write-Note "$label`: not a setting this script runs"; break }
    foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
    foreach ($k in $table[$label].Keys) { Set-Item "Env:$k" $table[$label][$k] }
    $json = "$out\$label.json"
    Remove-Item $json -ErrorAction SilentlyContinue -Confirm:$false
    $began = Get-Date
    $arguments = "`"$S\async_hazard.py`" --label $label --out `"$json`""
    $p = Start-Process -FilePath $py -ArgumentList $arguments -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out\$label.log" -RedirectStandardError "$out\$label.err"
    $handle = $p.Handle          # kept, or Windows PowerShell loses the exit code
    Write-Note "$label`: started, process $($p.Id)"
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
