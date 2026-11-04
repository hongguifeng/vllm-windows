[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ServerScript,
    [Parameter(Mandatory = $true)]
    [string]$Name,
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [string]$Model = '',
    # The id clients must send in the OpenAI request body (--served-model-name).
    # Printed alongside the checkpoint path so the two are not confused.
    [string]$ServedModel = '',
    [int]$TimeoutSec = 1800,
    [string[]]$ServerArgs = @(),
    # Re-entry guard. -1 skips the card check; the port check always runs.
    [int]$GuardGpu = -1,
    [int]$GuardUsedMiB = 4096,
    [switch]$SkipGuard
)

$ErrorActionPreference = 'Stop'
$repo = 'D:\code\vllm-windows'
$logDir = "$repo\_dev\out\logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

if (-not (Test-Path -LiteralPath $ServerScript)) {
    throw "server script not found: $ServerScript"
}

# Two engines on one card blow the VRAM budget -- the second one cannot allocate
# and usually takes the first one down with it. Check before launching, never after.
function Test-PortListening([int]$p) {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $client.Connect('127.0.0.1', $p)
        $ok = $client.Connected
        $client.Close()
        return $ok
    } catch {
        return $false
    }
}

if (-not $SkipGuard) {
    if (Test-PortListening $Port) {
        Write-Host "ERROR: 127.0.0.1:$Port already has a listener -- a service is up." -ForegroundColor Red
        Write-Host "Stop it first, then start again:" -ForegroundColor Yellow
        Write-Host "  & D:\code\vllm-windows\stop_vllm.ps1 -Port $Port" -ForegroundColor Yellow
        Write-Host 'Nothing was launched. (-SkipGuard to start anyway.)' -ForegroundColor DarkGray
        exit 1
    }
    if ($GuardGpu -ge 0) {
        $raw = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GuardGpu 2>$null
        $used = 0
        if ($raw) { [void][int]::TryParse(($raw -replace '\D', ''), [ref]$used) }
        $uuid = (& nvidia-smi --query-gpu=gpu_uuid --format=csv,noheader -i $GuardGpu 2>$null)
        $apps = @(& nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>$null |
            Where-Object { $_ -like "$uuid,*" })
        if ($used -ge $GuardUsedMiB) {
            Write-Host "ERROR: GPU $GuardGpu already holds $used MiB -- another engine is on that card." -ForegroundColor Red
            if ($apps.Count) {
                Write-Host "compute apps: $($apps -join '; ')" -ForegroundColor Yellow
                Write-Host "stop by pid : $(& { ($apps | ForEach-Object { ($_ -split ',')[1] }) -join ' ' })" -ForegroundColor Yellow
            } else {
                Write-Host 'no Windows compute app listed -- the holder may live inside WSL.' -ForegroundColor Yellow
            }
            Write-Host "Nothing was launched. (-SkipGuard to start anyway.)" -ForegroundColor DarkGray
            exit 1
        }
    }
}

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdoutLog = "$logDir\${Name}_${stamp}.stdout.log"
$stderrLog = "$logDir\${Name}_${stamp}.stderr.log"

Write-Host "=== starting $Name ===" -ForegroundColor Cyan
if ($Model) { Write-Host "model  : $Model" }
if ($ServedModel) { Write-Host "served : $ServedModel" }
Write-Host "port   : $Port"
Write-Host "logs  : $stdoutLog"
Write-Host "        $stderrLog"
Write-Host ''

$child = Start-Process -FilePath 'powershell.exe' `
    -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $ServerScript) + $ServerArgs) `
    -WorkingDirectory 'C:\Users\hong' `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

Write-Host "launcher pid: $($child.Id)"
Write-Host 'waiting for /health; startup output follows:' -ForegroundColor Yellow
Write-Host ''

$stdoutOffset = 0L
$stderrOffset = 0L
$started = Get-Date
$healthUri = "http://127.0.0.1:$Port/health"
$script:logScan = ''

function Get-ServedModelIds([int]$p) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$p/v1/models" -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
        $data = ($resp.Content | ConvertFrom-Json).data
        return @($data | ForEach-Object { $_.id } | Where-Object { $_ })
    } catch {
        return @()
    }
}

function Show-LogDelta([string]$Path, [long]$Offset, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path)) { return $Offset }
    try {
        $text = Get-Content -LiteralPath $Path -Raw -ErrorAction Stop
    } catch {
        return $Offset
    }
    if ($text.Length -le $Offset) { return $Offset }
    $delta = $text.Substring([int]$Offset)
    if ($delta.Trim().Length -gt 0) {
        Write-Host ("[{0}] {1}" -f $Label, $delta.TrimEnd())
    $script:logScan += "`n" + $delta
    if ($script:logScan.Length -gt 300000) { $script:logScan = $script:logScan.Substring($script:logScan.Length - 150000) }
    }
    return [long]$text.Length
}

while (((Get-Date) - $started).TotalSeconds -lt $TimeoutSec) {
    $stdoutOffset = Show-LogDelta $stdoutLog $stdoutOffset 'out'
    $stderrOffset = Show-LogDelta $stderrLog $stderrOffset 'err'

    # A crashed engine core leaves the API server alive, so the child process
    # check below never fires. Catch the fatal line in the log instead.
    $fatal = $script:logScan
    if ($fatal -match 'EngineCore failed to start|cudaHostRegister failed|CUDA error: an illegal memory access') {
        Write-Host ''
        Write-Host "ERROR: $Name hit a fatal error during startup" -ForegroundColor Red
        Write-Host "stdout: $stdoutLog"
        Write-Host "stderr: $stderrLog"
        Write-Host 'stop    : D:\code\vllm-windows\stop_vllm.ps1'
        exit 1
    }

    try {
        $response = Invoke-WebRequest -Uri $healthUri -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
        if ($response.StatusCode -eq 200) {
            $stdoutOffset = Show-LogDelta $stdoutLog $stdoutOffset 'out'
            $stderrOffset = Show-LogDelta $stderrLog $stderrOffset 'err'
            $elapsed = [int]((Get-Date) - $started).TotalSeconds
            Write-Host ''
            Write-Host "=== $Name is ready (${elapsed}s) ===" -ForegroundColor Green
            Write-Host "endpoint: http://127.0.0.1:$Port/v1"
            Write-Host "health  : $healthUri"
            Write-Host "metrics : http://127.0.0.1:$Port/metrics"
            if ($Model) { Write-Host "model   : $Model" }
            # Ask the running server what it actually serves; that id is what the
            # request body must name, and it beats guessing from -ServedModel.
            $served = Get-ServedModelIds -Port $Port
            if ($served) { Write-Host "served  : $($served -join ', ')" -ForegroundColor Yellow }
            elseif ($ServedModel) { Write-Host "served  : $ServedModel" }
            Write-Host "stdout  : $stdoutLog"
            Write-Host "stderr  : $stderrLog"
            Write-Host 'stop    : D:\code\vllm-windows\stop_vllm.ps1'
            exit 0
        }
    } catch {
        # The server is still loading, compiling, or has not bound the port yet.
    }

    if (-not (Get-Process -Id $child.Id -ErrorAction SilentlyContinue)) {
        $stdoutOffset = Show-LogDelta $stdoutLog $stdoutOffset 'out'
        $stderrOffset = Show-LogDelta $stderrLog $stderrOffset 'err'
        Write-Host ''
        Write-Host "ERROR: $Name launcher exited before /health became ready" -ForegroundColor Red
        Write-Host "stdout: $stdoutLog"
        Write-Host "stderr: $stderrLog"
        exit 1
    }
    Start-Sleep -Seconds 2
}

$stdoutOffset = Show-LogDelta $stdoutLog $stdoutOffset 'out'
$stderrOffset = Show-LogDelta $stderrLog $stderrOffset 'err'
Write-Host ''
Write-Host "ERROR: timed out after $TimeoutSec seconds waiting for $healthUri" -ForegroundColor Red
Write-Host "stdout: $stdoutLog"
Write-Host "stderr: $stderrLog"
Write-Host 'The process is still running; use stop_vllm.ps1 if it needs to be stopped.'
exit 1
