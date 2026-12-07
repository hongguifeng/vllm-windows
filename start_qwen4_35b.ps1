# SPDX-License-Identifier: Apache-2.0
# Start the Qwen4-35B-A3B-FP8 service (the `qwen4_exp` architecture).
#
# This is the root-level entry point; it forwards to _dev\bin\_qwen4_35b_serve.ps1
# through _start_vllm_service.ps1, which waits on /health and keeps stdout/stderr
# under _dev\out\logs. Verified numbers and the dead ends are in
# _dev\docs\QWEN4_35B_A3B_WINDOWS.md.
#
#   .\start_qwen4_35b.ps1                       # 1M ctx, MTP3, text only, :8100
#   .\start_qwen4_35b.ps1 -MaxLen 262144        # 3x the 1M-request concurrency
#   .\start_qwen4_35b.ps1 -WithVision           # keep the vision tower (-1.5 GiB KV)
#   .\start_qwen4_35b.ps1 -BatchedTokens 8192   # +5-7% prefill, -3.5% KV pool
#   .\start_qwen4_35b.ps1 -DryRun               # print the argv, start nothing
#
# Stop it with .\stop_vllm.ps1 -Port 8100.

[CmdletBinding()]
param(
    [string]$Model = 'D:\models\Qwen4-35B-A3B-FP8',
    [string]$ServedName = 'qwen4-35b-a3b',
    [int]$Port = 8100,
    [int]$Gpu = 0,
    [int]$MaxLen = 1048576,
    [int]$MaxSeqs = 4,
    [int]$BatchedTokens = 4096,
    [int]$Mtp = 3,
    [double]$MemUtil = 0.90,
    # The 0.83 GiB vision tower is off by default: it buys ~1.5 GiB of KV pool
    # (23.2 KiB per token here) and the checkpoint is text-first in practice.
    [switch]$WithVision,
    [switch]$NoMtp,
    [switch]$NoIndexShare,
    [switch]$NoGraphs,
    [switch]$ThinkingOn,
    [switch]$NoTools,
    [switch]$NoReasoningParser,
    [string]$ToolParser = 'qwen3_xml',
    [switch]$SkipGuard,
    # Kill whatever holds the port or the engine handshake port first.
    [switch]$Force,
    [switch]$DryRun,
    [int]$TimeoutSec = 900,
    [string]$Venv = 'D:\code\vllm-windows'
)

$ErrorActionPreference = 'Stop'
$repo = 'D:\code\vllm-windows'
$launcher = "$repo\_dev\bin\_qwen4_35b_serve.ps1"

if (-not (Test-Path -LiteralPath "$Model\config.json")) {
    Write-Host "ERROR: model config not found: $Model\config.json" -ForegroundColor Red
    exit 1
}

$args = @(
    '-Model', $Model,
    '-ServedName', $ServedName,
    '-Venv', $Venv,
    '-Port', "$Port",
    '-Gpu', "$Gpu",
    '-MaxLen', "$MaxLen",
    '-MaxSeqs', "$MaxSeqs",
    '-BatchedTokens', "$BatchedTokens",
    '-MemUtil', "$MemUtil",
    '-Mtp', "$Mtp"
)
if (-not $WithVision) { $args += '-TextOnly' }
if ($NoMtp) { $args += '-NoMtp' }
if ($NoIndexShare) { $args += '-NoIndexShare' }
if ($NoGraphs) { $args += '-NoGraphs' }
if ($ThinkingOn) { $args += '-ThinkingOn' }
if ($NoTools) { $args += '-NoTools' }
if ($NoReasoningParser) { $args += '-NoReasoningParser' }
if ($ToolParser) { $args += @('-ToolParser', $ToolParser) }

# -DryRun prints the composed argv and returns; going through the service wrapper
# would wait on /health and could report an already-running server as "ready".
if ($DryRun) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcher @args -DryRun
    exit $LASTEXITCODE
}
if ($Force) { $args += '-Force' }

& "$repo\_start_vllm_service.ps1" `
    -ServerScript $launcher `
    -Name 'qwen4-35b-a3b' `
    -Port $Port `
    -Model $Model `
    -ServedModel $ServedName `
    -TimeoutSec $TimeoutSec `
    -GuardGpu $Gpu `
    -SkipGuard:$SkipGuard `
    -ServerArgs $args
exit $LASTEXITCODE
