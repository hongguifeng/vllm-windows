# SPDX-License-Identifier: Apache-2.0
# Serve Qwen4-35B-A3B-FP8 (the `qwen4_exp` architecture) on this tree.
#
# Measured on the single unlocked GA100 here (sm_80, 79.98 GiB): 37.8 GiB of
# weights on the card, the 19.07 GiB n-gram table pinned in host RAM, a
# 1.44M-token KV pool at -MaxLen 1048576 -MemUtil 0.90, 162 tok/s decode with
# MTP3 + index_share, 14.9k tok/s prefill (6.3k prompt). See
# _dev\docs\QWEN4_35B_A3B_WINDOWS.md for the full set of numbers and the dead ends.
#
#   & D:\code\vllm-windows\_dev\bin\_qwen4_35b_serve.ps1 -DryRun   # argv only
#   & D:\code\vllm-windows\_dev\bin\_qwen4_35b_serve.ps1 -TextOnly # drop vision
#   & D:\code\vllm-windows\_dev\bin\_qwen4_35b_serve.ps1 -MaxLen 262144
#
# Three things are load-bearing:
#   * VLLM_USE_FLASHINFER_SAMPLER=0 -- flashinfer JIT-builds its sampling module
#     through ninja and nvcc, and without them the engine dies in
#     sample_tokens warmup with FileNotFoundError [WinError 2]. The Linux arm
#     disables it for the same reason.
#   * --tokenizer <model>\tokenizer-compat -- the checkpoint's own tokenizer is
#     tiktoken-based, needs trust_remote_code and ships no chat template. The
#     compat dir is a plain fast tokenizer with matching token ids plus
#     chat_template.jinja.
#   * -Mtp 3 with index_share_for_mtp_iteration -- 106 -> 162 tok/s measured
#     here; the checkpoint has no index_share flag of its own, so it has to be
#     passed explicitly.

[CmdletBinding()]
param(
    [string]$Model = 'D:\models\Qwen4-35B-A3B-FP8',
    [string]$ServedName = 'qwen4-35b-a3b',
    [string]$Venv = 'D:\code\vllm-windows',
    # '' inherits the caller's CUDA_VISIBLE_DEVICES (usually card 0).
    [string]$Gpu = '',
    [int]$Port = 8100,
    [int]$MaxLen = 1048576,
    [double]$MemUtil = 0.90,
    [int]$MaxSeqs = 4,
    [int]$BatchedTokens = 4096,
    [int]$Mtp = 3,
    [switch]$NoMtp,
    # The n-gram table stays in pinned host RAM either way; -TextOnly drops the
    # 0.83 GiB vision tower and its encoder cache, worth ~1.5 GiB of KV.
    [switch]$TextOnly,
    [switch]$NoIndexShare,
    [switch]$NoGraphs,
    [switch]$ThinkingOn,
    [string]$ToolParser = 'qwen3_xml',
    [switch]$NoTools,
    [switch]$NoReasoningParser,
    # Kill whatever holds -Port or the engine handshake port instead of failing.
    [switch]$Force,
    # 0 = derive one from -Port; see the port guard below.
    [int]$DpRpcPort = 0,
    [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
$REPO = 'D:\code\vllm-windows'
$DEV = "$REPO\_dev"
$py = "$Venv\.venv\Scripts\python.exe"

# Windows PowerShell 5.1 (what _start_vllm_service.ps1 spawns) hands a native
# command's argument to the CRT parser without escaping embedded quotes, so a
# JSON value has to arrive pre-escaped: today '{\"method\":\"mtp\"}' lands as
# {"method":"mtp"} while the raw string lands as {method:mtp} and argparse
# rejects it. PowerShell 7 passes the raw form through untouched, so escaping
# there would corrupt it instead.
function ConvertTo-CliJson([string]$json) {
    if ($PSVersionTable.PSVersion.Major -le 5) { return $json -replace '"', '\"' }
    return $json
}

if (-not (Test-Path -LiteralPath $py)) {
    Write-Host "ERROR: no python at $py" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path -LiteralPath "$Model\config.json")) {
    Write-Host "ERROR: model config not found: $Model\config.json" -ForegroundColor Red
    exit 1
}
$tokenizerDir = Join-Path $Model 'tokenizer-compat'
if (-not (Test-Path -LiteralPath (Join-Path $tokenizerDir 'tokenizer_config.json'))) {
    Write-Host "ERROR: no tokenizer-compat under $Model -- see _dev\docs\QWEN4_35B_A3B_WINDOWS.md" -ForegroundColor Red
    exit 1
}

# The released checkpoint says model_type=qwen4_moe; this tree only registers
# qwen4_exp. The rename is four keys and lives in the checkpoint, because
# --hf-overrides does not reach SpeculativeConfig's architecture whitelist.
$cfg = Get-Content -LiteralPath "$Model\config.json" -Raw | ConvertFrom-Json
if ($cfg.model_type -ne 'qwen4_exp') {
    Write-Host "ERROR: $Model\config.json has model_type '$($cfg.model_type)', not 'qwen4_exp'." -ForegroundColor Red
    Write-Host "       Rewrite the four names (config.json.orig keeps the release copy):" -ForegroundColor Yellow
    Write-Host '         architectures        = ["Qwen4ExpForConditionalGeneration"]' -ForegroundColor Yellow
    Write-Host '         model_type             = "qwen4_exp"' -ForegroundColor Yellow
    Write-Host '         text_config.model_type = "qwen4_exp_text"' -ForegroundColor Yellow
    Write-Host '         vision_config.model_type = "qwen4_exp"' -ForegroundColor Yellow
    exit 1
}

# The engine handshake socket is machine-global by default (29550) and on
# Windows it is a fixed TCP port, so a crashed instance keeps it bound and the
# next start dies with "ZMQError: Address in use". Give each -Port its own.
if ($DpRpcPort -le 0) { $DpRpcPort = 29550 + ($Port % 1000) }
foreach ($p in $DpRpcPort, $Port) {
    $conn = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($conn) {
        $pids = ($conn | Select-Object -ExpandProperty OwningProcess -Unique) -join ', '
        if ($DryRun) {
            Write-Host "port $p held by PID $pids (-DryRun: reporting only, nothing killed)" -ForegroundColor DarkGray
        } elseif ($Force) {
            Write-Host "port $p held by PID $pids - killing (-Force)" -ForegroundColor Yellow
            $pids -split ', ' | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 2
        } else {
            Write-Host "ERROR: port $p is already in use by PID $pids" -ForegroundColor Red
            Write-Host '       (a leftover EngineCore? re-run with -Force to kill it)' -ForegroundColor Yellow
            exit 1
        }
    }
}

# This tree, not the 2026-09-26 copy in the venv's site-packages. That copy is
# older than the checkpoint's PLE layout and dies on load with
#   ValueError: There is no module or parameter named 'layers.1.ple.kv_proj'
# (it expects one fused kv_proj; this tree has key_proj + value_proj), so the
# PYTHONPATH below is what makes the model load at all -- every number in the
# header was measured this way.
$env:PYTHONPATH = $REPO
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:VSLANG = '1033'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:False'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
if ($Gpu -ne '') { $env:CUDA_VISIBLE_DEVICES = $Gpu }

$argv = @(
    '-u', '-m', 'vllm.entrypoints.openai.api_server',
    '--model', $Model,
    '--tokenizer', $tokenizerDir,
    '--served-model-name', $ServedName,
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--max-model-len', "$MaxLen",
    '--gpu-memory-utilization', "$MemUtil",
    '--max-num-seqs', "$MaxSeqs",
    '--max-num-batched-tokens', "$BatchedTokens",
    '--data-parallel-rpc-port', "$DpRpcPort",
    '--enable-prefix-caching'
)
if ($NoGraphs) { $argv += '--enforce-eager' }
if ($TextOnly) { $argv += '--language-model-only' }

if (-not $NoMtp -and $Mtp -gt 0) {
    # index_share keeps the MTP layer to one forward per step; measured
    # acceptance length 2.12 -> 2.30 and decode 145 -> 162 tok/s.
    $spec = [ordered]@{ method = 'mtp'; num_speculative_tokens = $Mtp }
    if (-not $NoIndexShare) { $spec['index_share_for_mtp_iteration'] = $true }
    $argv += @('--speculative-config', (ConvertTo-CliJson ($spec | ConvertTo-Json -Compress)))
}

if (-not $ThinkingOn) {
    # Without this the chat reply carries its reasoning as body text.
    $argv += @('--default-chat-template-kwargs', (ConvertTo-CliJson '{"enable_thinking":false}'))
}
if (-not $NoReasoningParser) { $argv += @('--reasoning-parser', 'qwen3') }
if (-not $NoTools) {
    $argv += @('--enable-auto-tool-choice', '--tool-call-parser', $ToolParser)
}

Write-Host ''
Write-Host '==== qwen4-35b-a3b ====' -ForegroundColor Cyan
Write-Host ("python : $py")
Write-Host ("model  : $Model")
Write-Host ("served : $ServedName")
Write-Host ("gpu    : CUDA_VISIBLE_DEVICES=$Gpu")
Write-Host ("limits : max-model-len $MaxLen, max-num-seqs $MaxSeqs, batched $BatchedTokens, mem-util $MemUtil")
Write-Host ("spec   : $(if ($NoMtp -or $Mtp -le 0) { 'none' } else { "mtp x$Mtp$(if ($NoIndexShare) { ' (no index_share)' } else { ' + index_share' })" })")
Write-Host ("vision : $(if ($TextOnly) { 'off (--language-model-only)' } else { 'on' })")
Write-Host ''

if ($DryRun) {
    Write-Host 'argv:' -ForegroundColor DarkGray
    Write-Host ("  $py " + ($argv -join ' ')) -ForegroundColor DarkGray
    Write-Host '(-DryRun: nothing started)' -ForegroundColor DarkGray
    exit 0
}

New-Item -ItemType Directory -Path "$DEV\out\logs" -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = "$DEV\out\logs\qwen4-35b-a3b_$stamp.log"
Write-Host "log    : $log" -ForegroundColor DarkGray
Write-Host ''

# Outside the repo so the checked-out vllm\ tree cannot shadow the package on
# sys.path by cwd; PYTHONPATH above makes the choice explicit.
Push-Location 'C:\Users\hong'
try {
    & $py @argv *>&1 | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
Write-Host ''
Write-Host "exited with $code" -ForegroundColor Yellow
Write-Host "log: $log" -ForegroundColor DarkGray
exit $code
