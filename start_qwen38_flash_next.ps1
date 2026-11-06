# Front door for the Flash-Next service: builds the launcher arguments, starts it
# detached through _start_vllm_service.ps1, and waits for /health.
#
#   & D:\code\vllm-windows\start_qwen38_flash_next.ps1              # GPU1, :9393
#   & D:\code\vllm-windows\start_qwen38_flash_next.ps1 -Gpu 0       # the other card
#   & D:\code\vllm-windows\start_qwen38_flash_next.ps1 -Unc         # load the Uncensored AutoRound build
#   & ...\start_qwen38_flash_next.ps1 -NoVision -MtpTokens 2        # text-only arm
#   & ...\start_qwen38_flash_next.ps1 -MaxPixels 0                  # uncapped images
#   & ...\start_qwen38_flash_next.ps1 -MaxImages 0                   # no image-count cap (default)
#   & ...\start_qwen38_flash_next.ps1 -MaxImages 8                   # cap at 8 images per request
# Vision is ON by default: the tower takes ~2.3 GiB out of the auto KV budget, which
# leaves MORE VRAM free than letting KV fill the whole 0.94 ceiling.
#   & ...\start_qwen38_flash_next.ps1 -CaptureSizes '[1,2,3,...,2048]'  # explicit graph coverage
#   & ...\start_qwen38_flash_next.ps1 -ThinkingOnDefault            # template default (thinking on)
#   & ...\start_qwen38_flash_next.ps1 -NoPromptTokensDetails         # hide the prefix-cache hit from usage
#
# One card's service is stopped by D:\code\vllm-windows\stop_vllm.ps1 -Gpu 0 (or
# -Gpu 1 / -Port 9393); with no argument it stops both, as before.
# A service running inside WSL is not visible to that script -- stop it with
# `wsl.exe -e bash -lc "~/code/qwen3.8-flash-next-cmp170hx/bin/stop.sh --check"`.
[CmdletBinding()]
param(
    [string]$Model = 'D:\models\Qwen3.8-Flash-Next-AutoRound-3bpw-MTP',
    [string]$ServedName = 'Qwen3.8-Flash-Next',
    [int]$Port = 9393,
    [int]$Gpu = 1,
    [int]$MaxLen = 262144,
    [int]$MaxSeqs = 4,
    [int]$BatchedTokens = 2048,
    # Fair chunked prefill; 0 (default) leaves scheduling identical to upstream.
    # 384 keeps a co-resident decode's step near 0.15 s while a long prompt
    # prefills instead of ~0.8 s at the 2048-token batch budget.
    [int]$PrefillChunkWithDecodes = 0,
    [int]$MaxNumPartialPrefills = 0,
    [double]$MemUtil = 0.96,
    [int]$KvGiB = 0,
    # KV block size and prefix-cache match unit. 1680/16 measured +7% at one user
    # and +13% at four on one 170HX with MTP-3 (_dev/docs/
    # FLASHNEXT_SINGLE_CARD_ACCEL_2026-10-21.md). -BlockSize 0 -PrefixMatchUnit 0
    # restores the engine's own choice.
    [int]$BlockSize = 1680,
    [int]$PrefixMatchUnit = 16,
    # Host-RAM KV tier (GiB) for contexts evicted from the card, and where its
    # backing file lives on Windows. On by default: 16 GiB was measured working
    # end to end (blocks evicted to it come back on a prefix hit, 11,600 of
    # 11,612 cached tokens, identical greedy output), and with write-back the
    # prefill tax is ~2% instead of ~8%. Pass -KvOffloadGb 0 to turn it off for
    # pure batch scanning. It buys reuse, not concurrency.
    [int]$KvOffloadGb = 16,
    # Empty (default) means <base>\<Port>: every instance gets its own tier
    # directory, so two services on one host (e.g. production on 9393 and an
    # experiment on 9402) can both run KV offload without sharing a region file
    # or a cache directory. Pass an explicit path to share one.
    [string]$KvOffloadDir = '',
    # Write-volume probe for the KV tier: store a block only after this many
    # prefix-cache lookups (0 = engine default, i.e. store every block once).
    [int]$KvOffloadStoreThreshold = 0,
    # Tier connector. SimpleCPUOffloadConnector + -KvOffloadLazy is the
    # write-back variant (store blocks the free queue is about to evict).
    [string]$KvOffloadConnector = 'OffloadingConnector',
    [switch]$KvOffloadLazy,
    # Write-back: copy a computed chunk only when its blocks near eviction.
    # Write-back: copy a computed chunk only when its blocks near eviction.
    # On by default; -KvOffloadWriteThrough restores write-through.
    [switch]$KvOffloadStoreOnEvict = $true,
    [switch]$KvOffloadWriteThrough,
    # Empty (default) = production behaviour unchanged. Bracketed list reproduces
    # the WSL arm's explicit CUDA-graph capture coverage.
    [string]$CaptureSizes = '',
    # Row cache and AIO queue depth are the measured lever for long prefill:
    # 32768-token TTFT drops 15-19% going from 512 MiB / depth 256 to 8192 MiB /
    # depth 512, with no regression at 8192 tokens (_dev/docs/PREFILL_KNOB_CLAIM_AB.md).
    # 8192 MiB holds 19.2M of the 320M PLE rows (row_bytes 320) and costs ~7.5 GiB
    # of host RAM; commit headroom stayed >63 GiB throughout that campaign.
    [int]$PleDepth = 512,
    [int]$PleCacheMb = 8192,
    [int]$PleWorkers = 16,
    [int]$PlePrefetchTokens = 16384,
    [int]$MtpTokens = 3,
    # Speculation method. 'dflash' (default) serves inco.ai's DFlash 2 drafter,
    # which drafts -DflashDrafts tokens in one pass; 'mtp' uses the checkpoint's
    # own head, 'none' turns speculation off. Measured on one 170HX: DFlash wins
    # for single-user code and loses on Chinese prose and at 2+ users
    # (_dev/docs/FLASHNEXT_SINGLE_CARD_ACCEL_2026-10-21.md); pass -Spec mtp to go
    # back to the native head.
    [ValidateSet('auto', 'mtp', 'dflash', 'none')]
    [string]$Spec = 'dflash',
    [string]$Drafter = 'D:\models\Qwen3.8-Flash-Next-DFlash2',
    [int]$DflashDrafts = 7,
    # Draft count by concurrency, e.g. '[[1,2,7],[3,4,5],[5,48,3]]' (upstream
    # num_speculative_tokens_per_batch_size). Empty (default) = fixed -DflashDrafts.
    [string]$SpecSchedule = '',
    # Acceptance-adaptive draft count. Default -1 means "follow -MtpTokens",
    # i.e. the feature is on. Pass 0 to turn it off, which keeps speculative
    # decoding byte-identical to a fixed draft count. Value is the maximum
    # verification width the policy may choose, so it must not exceed -MtpTokens.
    [int]$AdaptiveK = -1,
    [string]$Venv = 'D:\code\vllm-windows\.flashnext-root',
    [switch]$NoVision,
    [int]$MaxPixels = 1310720,
    # 0 (default) = no per-prompt image cap; the context window is the only limit.
    [int]$MaxImages = 0,
    [switch]$NoAllocHeal,
    [switch]$NoMtp,
    # Host-side PLE ids (see _dev\bin\_flashnext_struct_serve.ps1). Default off;
    # measured +11% on single-user prose and neutral on code.
    # Host-side PLE ids are ON by default since 2026-10-29; -NoPleHostIds
    # restores the GPU ids path for a control instance.
    # Serve the PLE table from pinned host RAM (fp8 checkpoint, no SSD offload).
    # Share one host-resident PLE table between services instead of pinning a copy each.
    [switch]$PleShared,
    [string]$PleSharedName = 'qwen38-ple-fp8',
    # Second service: read PLE rows from the shared host-RAM section the first
    # service owns, so both GPUs serve one in-memory table without a second copy.
    [switch]$PleRamCache,
    [switch]$PleHostRam,
    [switch]$NoPleHostIds,
    [switch]$NoGraphs,
    [switch]$SkipGuard,
    # Kill whatever holds the engine handshake port (29550) or -Port instead of
    # failing fast; see the guard in _flashnext_struct_serve.ps1.
    [switch]$Force,
    [switch]$DryRun,
    [switch]$Async,
    [switch]$NoAsync,
    [int]$TimeoutSec = 1800,
    [string]$ToolParser = 'qwen3_xml',
    [switch]$NoTools,
    [switch]$NoReasoningParser,
    [switch]$ThinkingOnDefault,
    # usage.prompt_tokens_details.cached_tokens is reported unless this is passed.
    [switch]$NoPromptTokensDetails,
    # Swaps the default checkpoint to the AutoRound Uncensored build; an explicit
    # -Model/-ServedName still overrides it.
    [switch]$Unc
)

$ErrorActionPreference = 'Stop'
$repo = 'D:\code\vllm-windows'
$launcher = "$repo\_dev\bin\_flashnext_struct_serve.ps1"

# Some engine paths JIT-compile flashinfer kernels (a DFlash drafter reaches one
# that MTP never does), and that build shells out to ninja and cl.exe. Source the
# toolchain environment so every instance inherits it, and pin the compiler log
# to English: flashinfer reads it with text=True, and a GBK locale raises
# UnicodeDecodeError inside the build.
$envScript = "$repo\_dev\bin\_env.ps1"
if (Test-Path -LiteralPath $envScript) { . $envScript }

if ($PleShared) {
    # One pagefile-backed table shared by every service started with this name.
    $PleHostRam = $true
    $env:VLLM_PLE_SHARED_SECTION = $PleSharedName
}
if ($PleRamCache) {
    # Attach to that table instead of pinning a second copy of it.
    $env:VLLM_PLE_RAM_SECTION = $PleSharedName
}
$env:VSLANG = '1033'
$env:PATH = "$Venv\.venv\Scripts;$env:PATH"

# -Unc swaps the default checkpoint to the AutoRound Uncensored build and
# gives it a distinct served name so clients can tell it apart from the censored
# default. An explicitly passed -Model/-ServedName always wins.
if ($Unc) {
    if (-not $PSBoundParameters.ContainsKey('Model')) {
        $Model = 'D:\models\Qwen3.8-Flash-Next-Uncensored-AutoRound-3bpw-MTP'
    }
}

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
    '-KvGiB', "$KvGiB",
    '-PleDepth', "$PleDepth",
    '-PleCacheMb', "$PleCacheMb",
    '-PleWorkers', "$PleWorkers",
    '-PlePrefetchTokens', "$PlePrefetchTokens",
    '-FullWeights'
    # -PleSsd is appended below unless -PleHostRam is given.
)
if ($CaptureSizes) { $args += @('-CaptureSizes', $CaptureSizes) }
if ($PrefillChunkWithDecodes -gt 0) {
    $args += @('-PrefillChunkWithDecodes', "$PrefillChunkWithDecodes")
}
if ($MaxNumPartialPrefills -gt 0) {
    $args += @('-MaxNumPartialPrefills', "$MaxNumPartialPrefills")
}
if ($BlockSize -gt 0) { $args += @('-BlockSize', "$BlockSize") }
if ($PrefixMatchUnit -gt 0) { $args += @('-PrefixMatchUnit', "$PrefixMatchUnit") }
if (-not $PleHostRam -and -not $PleRamCache) { $args += '-PleSsd' }
if ($PleRamCache) { $args += @('-PleRamCache', '-PleRamSection', $PleSharedName) }
$args += @('-KvOffloadGb', "$KvOffloadGb")
if ($KvOffloadDir) {
    if ($KvOffloadGb -le 0) {
        Write-Warning "-KvOffloadDir is ignored while the KV tier is off (pass -KvOffloadGb <GiB> to enable it)."
    } else {
        $args += @('-KvOffloadDir', $KvOffloadDir)
    }
}
if ($KvOffloadStoreThreshold -gt 0) {
    $args += @('-KvOffloadStoreThreshold', "$KvOffloadStoreThreshold")
}
if ($KvOffloadConnector -ne 'OffloadingConnector') {
    $args += @('-KvOffloadConnector', $KvOffloadConnector)
}
if ($KvOffloadLazy) { $args += '-KvOffloadLazy' }
if ($KvOffloadStoreOnEvict -and -not $KvOffloadWriteThrough) {
    $args += '-KvOffloadStoreOnEvict'
}
if ($KvOffloadWriteThrough) { $args += '-KvOffloadWriteThrough' }
if (-not $NoGraphs) { $args += '-Graphs' }
if ($NoAllocHeal) { $args += '-NoAllocHeal' }
if ($NoPleHostIds) { $args += '-NoPleHostIds' }
if ($DryRun) { $args += '-DryRun' }
# Vision is ON by default; -NoVision falls back to the inner script's text-only
# default (that is what the measurement arms use).
if (-not $NoVision) { $args += '-WithVision' }
$args += @('-MaxPixels', "$MaxPixels")
$args += @('-MaxImages', "$MaxImages")
if (-not $NoMtp) { $args += @('-Mtp', '-MtpTokens', "$MtpTokens") }
if ($AdaptiveK -ne -1) { $args += @('-AdaptiveK', "$AdaptiveK") }
# The method is explicit whenever it is not the production default, so -NoMtp
# still means "no speculation" and -Spec dflash overrides the MTP flags above.
if ($Spec -ne 'auto') { $args += @('-Spec', $Spec) }
if ($SpecSchedule) { $args += @('-SpecSchedule', $SpecSchedule) }
if ($Spec -eq 'dflash') {
    $args += @('-Drafter', $Drafter, '-DflashDrafts', "$DflashDrafts")
}
if ($Async -and -not $NoAsync) { $args += '-AsyncSched' }
if ($NoTools) { $args += '-NoTools' }
if ($NoReasoningParser) { $args += '-NoReasoningParser' }
if ($ThinkingOnDefault) { $args += '-ThinkingOnDefault' }
if ($ToolParser) { $args += @('-ToolParser', $ToolParser) }
# Cached-prompt reporting is ON by default here; pass through only the off switch.
if ($NoPromptTokensDetails) { $args += '-NoPromptTokensDetails' }

# -DryRun prints the composed command and returns. Do not go through the service
# wrapper, which waits on /health and would report an OLD server as "ready".
# A child powershell parses $args as named parameters; an in-process @args splat
# would bind them positionally.
if ($DryRun) {
    # Still reaches the port guard, which only reports under -DryRun.
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $launcher @args
    exit $LASTEXITCODE
}
if ($Force) { $args += '-Force' }

& "$repo\_start_vllm_service.ps1" `
    -ServerScript $launcher `
    -Name 'qwen38-flash-next-win' `
    -Port $Port `
    -Model $Model `
    -ServedModel $ServedName `
    -TimeoutSec $TimeoutSec `
    -GuardGpu $Gpu `
    -SkipGuard:$SkipGuard `
    -ServerArgs $args
exit $LASTEXITCODE


