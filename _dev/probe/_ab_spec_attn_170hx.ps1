# A/B the 170HX split-KV verify tuning on the 27B service.
#
# Two arms, two knobs apart (VLLM_SPEC_ATTN_TILE / _WARPS): 32 + 4 warps is the kernel
# shape this repo shipped before 2026-11-10, 64 + 8 warps is the C1 shape
# _dev/patches/spec_attn_170hx/ installs. Everything else is the 170HX launcher's own
# default -- same checkpoint, same drafter, same KV pin, same context -- and each arm
# is a fresh process, so the prefix cache starts empty in both.
#
# start_qwen38_27b_170hx.ps1 serves in the FOREGROUND (start_server.ps1 ends in
# Invoke-Logged on the api_server and waits for it), so this drives it through
# Start-Process and waits for /health itself.
#
#   & .\_ab_spec_attn_170hx.ps1 -Gpu 1 -Port 8000
#   & .\_ab_spec_attn_170hx.ps1 -Smoke     # one boot, auto shape, no A/B
[CmdletBinding()]
param(
    [int]$Gpu = 1,
    [int]$Port = 8000,
    [int]$BootTimeoutSec = 900,
    [switch]$Smoke,
    [string]$OutDir = 'D:\code\vllm-windows\_dev\out\specattn_ab'
)

$ErrorActionPreference = 'Continue'
$repo = 'D:\code\vllm-windows'
$py = "$repo\.venv\Scripts\python.exe"
$probe = "$repo\_dev\probe\_step_probe.py"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$summary = "$OutDir\ab.txt"

$p32 = "$OutDir\prompt32k.txt"
$p120 = "$OutDir\prompt120k.txt"
if (-not (Test-Path $p32)) { & $py "$repo\_dev\probe\_mk_long_prompt.py" $p32 32000 }
if (-not (Test-Path $p120)) { & $py "$repo\_dev\probe\_mk_long_prompt.py" $p120 120000 }

function Wait-Health([int]$port, [int]$timeout, [string]$launcherLog) {
    $deadline = (Get-Date).AddSeconds($timeout)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
        if (-not (Get-Process -Id $script:launcherPid -ErrorAction SilentlyContinue)) {
            Write-Host "launcher exited before health; tail of ${launcherLog}:"
            Get-Content -LiteralPath $launcherLog -Tail 15 -ErrorAction SilentlyContinue
            return $false
        }
        Start-Sleep -Seconds 5
    }
    Write-Host "health never came up within ${timeout}s; tail of ${launcherLog}:"
    Get-Content -LiteralPath $launcherLog -Tail 20 -ErrorAction SilentlyContinue
    return $false
}

if ($Smoke) {
    # One boot with the shipped defaults (no shape override): does the auto rule
    # load, launch and answer at all?
    $arms = @(@{ tile = ''; warps = ''; label = 'shipped auto shape' })
} else {
    $arms = @(
        @{ tile = '32'; warps = '4'; label = 'legacy (pre-2026-11-10 shape: tile 32, 4 warps)' },
        @{ tile = '64'; warps = '8'; label = 'tuned (170HX shape at C1: tile 64, 8 warps)' }
    )
}

foreach ($arm in $arms) {
    $tile = $arm.tile
    $armTag = if ($tile) { "tile$tile`_w$($arm.warps)" } else { 'auto' }
    "=== arm $armTag : $($arm.label) ===" | Tee-Object -FilePath $summary -Append
    & "$repo\stop_vllm.ps1" -Port $Port *> "$OutDir\stop_before_$armTag.txt"
    Start-Sleep -Seconds 5

    if ($tile) { $env:VLLM_SPEC_ATTN_TILE = $tile } else { Remove-Item Env:VLLM_SPEC_ATTN_TILE -ErrorAction SilentlyContinue }
    if ($arm.warps) { $env:VLLM_SPEC_ATTN_WARPS = $arm.warps } else { Remove-Item Env:VLLM_SPEC_ATTN_WARPS -ErrorAction SilentlyContinue }
    $env:VLLM_SPEC_ATTN_DEBUG = '1'
    $launcherLog = "$OutDir\launcher_$armTag.txt"
    $launcherErr = "$OutDir\launcher_$armTag.err.txt"
    $t0 = Get-Date
    $proc = Start-Process -FilePath 'pwsh.exe' -PassThru -WorkingDirectory $repo `
        -ArgumentList @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', "$repo\start_qwen38_27b_170hx.ps1", '-Gpu', "$Gpu", '-Port', "$Port", '-Force') `
        -RedirectStandardOutput $launcherLog -RedirectStandardError $launcherErr
    $script:launcherPid = $proc.Id
    "launcher pid=$($proc.Id) log=$launcherLog" | Tee-Object -FilePath $summary -Append

    if (-not (Wait-Health -port $Port -timeout $BootTimeoutSec -launcherLog $launcherLog)) {
        "boot FAILED after $([int]((Get-Date) - $t0).TotalSeconds)s" | Tee-Object -FilePath $summary -Append
        & "$repo\stop_vllm.ps1" -Port $Port *> "$OutDir\stop_before_$armTag.txt"
        continue
    }
    "boot ok in $([int]((Get-Date) - $t0).TotalSeconds)s" | Tee-Object -FilePath $summary -Append

    # Confirm the knob reached the engine: the debug line prints the resolved shape.
    $dbg = Select-String -Path $launcherLog -Pattern '\[spec-attn\]' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($dbg) { "geometry: $($dbg.Line.Trim())" | Tee-Object -FilePath $summary -Append }
    else { "geometry: (no [spec-attn] line yet -- it appears on the first verify step)" |
            Tee-Object -FilePath $summary -Append }

    foreach ($case in @(
            @{ file = $p32; n = 256; r = 2; tag = '32k' },
            @{ file = $p120; n = 96; r = 1; tag = '120k' }
        )) {
        $out = "$OutDir\probe_$armTag`_$($case.tag).txt"
        & $py $probe --port $Port --model qwen3.8-27b -f $case.file -n $case.n `
            -i -r $case.r *> $out
        "probe $($case.tag) rc=$LASTEXITCODE -> $out" | Tee-Object -FilePath $summary -Append
    }

    $dbg = Select-String -Path $launcherLog -Pattern '\[spec-attn\]' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($dbg) { "geometry after probes: $($dbg.Line.Trim())" | Tee-Object -FilePath $summary -Append }

    & "$repo\stop_vllm.ps1" -Port $Port *> "$OutDir\stop_after_$armTag.txt"
    Start-Sleep -Seconds 6
}

"DONE" | Tee-Object -FilePath $summary -Append



