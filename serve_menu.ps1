# Qwen local service launcher: pick model, port and GPU, then start or stop.
$ErrorActionPreference = 'Continue'
$repo = 'D:\code\vllm-windows'
$fp8 = 'D:\models\Qwen3.8-Flash-Next-3bpw-fp8ple'
$models = @(
    @{ Key = '1'; Mode = 'host'; Label = 'Flash-Next 3bpw  FP8 表 -> 主机内存（最快，作为共享表的所有者）' },
    @{ Key = '2'; Mode = 'ssd';  Label = 'Flash-Next 3bpw  BF16 表 -> SSD（默认，可双服务）' },
    @{ Key = '3'; Mode = '27b';  Label = 'Qwen3.8-27B W4A16 -> GPU0 推荐' },
    @{ Key = '4'; Mode = 'ram';  Label = 'Flash-Next 3bpw  复用 [1] 常驻内存的表 -> 第二个服务（省内存）' },
    @{ Key = '5'; Mode = 'qwen4'; Label = 'Qwen4-35B-A3B FP8  1M 上下文 + MTP3 投机（需要一张 >=70 GiB 的卡）' }
)

function Show-Gpus {
    Write-Host '  GPU 现状:' -ForegroundColor DarkGray
    & nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | ForEach-Object { "    $_" }
}

function Read-Choice([string]$prompt, [string]$default) {
    $v = Read-Host $prompt
    if ([string]::IsNullOrWhiteSpace($v)) { return $default }
    return $v.Trim()
}

function Get-GpuUsedMiB([string]$index) {
    $v = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $index 2>$null
    $n = 0
    if ([int]::TryParse((($v | Select-Object -First 1) + '').Trim(), [ref]$n)) { return $n }
    return 0
}

function Test-GpuUsable([string]$index) {
    $used = Get-GpuUsedMiB $index
    if ($used -le 4096) { return $true }
    $live = (Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'vllm' } | Measure-Object).Count
    if ($live -gt 0) { return $true }
    Write-Host ("  [错误] GPU{0} 已被占用 {1:N0} MiB，且没有 vLLM 进程；新引擎加载不进去。" -f $index, $used) -ForegroundColor Red
    & nvidia-smi -i $index --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null |
        Select-Object -First 4 | ForEach-Object { Write-Host "         $_" -ForegroundColor Red }
    Write-Host '         先停掉上面的进程（或换一张卡），再启动。' -ForegroundColor Red
    return $false
}

function Get-NewestServeLog {
    Get-ChildItem (Join-Path $repo '_dev\out\logs') -Filter 'qwen38-flash-next-win_*.stdout.log' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
}

function Start-And-Watch {
    param([string[]]$argv)
    # Run the launcher in this console so its own [out]/[err] progress lines and
    # the final "launcher exited before /health" error are visible immediately;
    # redirecting them here would hide exactly the failure we need to see.
    & powershell @argv
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ''
        Write-Host ("  [启动失败] 启动器退出码 {0}；上面的 [out]/[err] 就是原因。" -f $code) -ForegroundColor Red
        $log = Get-NewestServeLog
        if ($log) {
            Write-Host ("  服务日志: {0}" -f $log.FullName) -ForegroundColor DarkGray
            Get-Content $log.FullName -Tail 8 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
        }
    } else {
        Write-Host '  服务已就绪。' -ForegroundColor Green
    }
    return $code
}
while ($true) {
    Clear-Host
    Write-Host '==========================================================' -ForegroundColor Cyan
    Write-Host '  Qwen 本地服务启动器' -ForegroundColor Cyan
    Write-Host '==========================================================' -ForegroundColor Cyan
    Show-Gpus
    Write-Host ''
    Write-Host '  模型（27B 要 GPU0；Flash-Next 要 64G 卡；Qwen4-35B 要 70 GiB 以上的卡）:'
    foreach ($m in $models) { Write-Host ('  [{0}] {1}' -f $m.Key, $m.Label) }
    Write-Host '  [8] 停止端口上的服务'
    Write-Host '  [9] 停止全部 vLLM 服务'
    Write-Host '  [0] 退出'
    Write-Host ''
    Write-Host '  直接回车 = [1] Flash-Next 3bpw 主机内存表 -> GPU1 :9393' -ForegroundColor Green
    Write-Host ''
    $choice = Read-Choice '请选择 [0-9]' '1'
    if ($choice -eq '0') { return }

    if ($choice -eq '8') {
        $port = Read-Choice '要停止的端口 [9393]' '9393'
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo 'stop_vllm.ps1') -Port $port
        Read-Host '按回车返回' | Out-Null
        continue
    }
    if ($choice -eq '9') {
        $ok = Read-Choice '确认停止所有 vLLM 服务? [y/N]' 'n'
        if ($ok -ieq 'y') { & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo 'stop_vllm.ps1') }
        Read-Host '按回车返回' | Out-Null
        continue
    }

    $model = $models | Where-Object { $_.Key -eq $choice }
    if (-not $model) { continue }
    $mode = $model.Mode

    $defaultPort = switch ($mode) { '27b' { '8000' } 'ram' { '9394' } 'qwen4' { '8100' } default { '9393' } }
    $port = Read-Choice "端口 [$defaultPort]" $defaultPort

    $qwen4MaxLen = '1048576'
    if ($mode -eq 'qwen4') {
        Write-Host ''
        Write-Host '  Qwen4-35B-A3B 需要 ~38 GiB 权重 + KV，至少要一张 70 GiB 的卡。'
        Show-Gpus
        $gpu = Read-Choice 'GPU [0]' '0'
        if ($gpu -notmatch '^\d+$') { Write-Host '  [错误] GPU 编号必须是数字。' -ForegroundColor Red; Start-Sleep 2; continue }
        $totalMiB = 0
        $rawTotal = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $gpu 2>$null
        if ($rawTotal) { [void][int]::TryParse((($rawTotal | Select-Object -First 1) + '').Trim(), [ref]$totalMiB) }
        if ($totalMiB -and $totalMiB -lt 71680) {
            Write-Host ("  [错误] GPU{0} 只有 {1:N0} MiB；这个 checkpoint 需要约 38 GiB 权重，装不下。" -f $gpu, $totalMiB) -ForegroundColor Red
            Read-Host '按回车返回' | Out-Null
            continue
        }
        Write-Host ''
        Write-Host '  上下文: [1] 1048576（默认，1M 请求并发 1.43x）  [2] 262144（约 3 倍并发）'
        $ctx = Read-Choice '上下文 [1]' '1'
        if ($ctx -eq '2') { $qwen4MaxLen = '262144' }
    } elseif ($mode -eq '27b') {
        Write-Host ''
        Write-Host '  GPU: [0] RTX 3090 24G（推荐）  [1] CMP 170HX #1  [2] CMP 170HX #2'
        $gpu = Read-Choice 'GPU [0]' '0'
        if ($gpu -notin @('0', '1', '2')) { Write-Host '  [错误] 只能是 0、1 或 2。' -ForegroundColor Red; Start-Sleep 2; continue }
    } else {
        Write-Host ''
        Write-Host '  Flash-Next 需要 64G 卡: [1] CMP 170HX #1  [2] CMP 170HX #2'
        Write-Host '  （GPU0 是 24G 的 3090，装不下 Flash-Next）'
        $defaultGpu = if ($mode -eq 'ram') { '2' } else { '1' }
        $gpu = Read-Choice "GPU [$defaultGpu]" $defaultGpu
        if ($gpu -eq '0') { Write-Host '  [错误] GPU0 只有 24G，Flash-Next 约 47 GiB 权重 + KV，装不下。' -ForegroundColor Red; Start-Sleep 3; continue }
        if ($gpu -notin @('1', '2')) { Write-Host '  [错误] 只能是 1 或 2。' -ForegroundColor Red; Start-Sleep 2; continue }
    }

    if ($mode -in @('host', 'ram') -and -not (Test-Path (Join-Path $fp8 'config.json'))) {
        Write-Host "  [错误] 找不到 FP8 主机表模型: $fp8" -ForegroundColor Red
        Read-Host '按回车返回' | Out-Null
        continue
    }

    if ($mode -eq 'ram') {
        $ownerUp = $false
        try {
            $null = Invoke-WebRequest 'http://127.0.0.1:9393/health' -UseBasicParsing -TimeoutSec 3
            $ownerUp = $true
        } catch { }
        if (-not $ownerUp) {
            Write-Host '  [错误] 没检测到 :9393 上的表所有者。' -ForegroundColor Red
            Write-Host '         请先用 [1] 在 GPU1 启动主机内存表服务，再回到这里启动第二个。' -ForegroundColor Yellow
            Read-Host '按回车返回' | Out-Null
            continue
        }
    }

    Write-Host ''
    Write-Host ('  模型: {0}   端口: {1}   GPU: {2}' -f $mode, $port, $gpu) -ForegroundColor Yellow
    if ($mode -eq 'host') {
        Write-Host '  注意: 主机内存表占约 48 GiB 常驻内存，只能有一个所有者。' -ForegroundColor Yellow
    }
    if ($mode -eq 'ram') {
        Write-Host '  注意: 本服务不再复制整张表，只映射 :9393 已在内存里的那份（不占固定内存预算）。' -ForegroundColor Yellow
    }
    if ($mode -eq 'qwen4') {
        Write-Host '  注意: 文本模式（--language-model-only），MTP3 + index_share；1M 上下文约 1.44M token 池。' -ForegroundColor Yellow
    }
    $preview = Read-Choice '只预览命令、不启动? [y/N]' 'n'
    if ($preview -notlike 'y') {
        if (-not (Test-GpuUsable $gpu)) { Read-Host '按回车返回' | Out-Null; continue }
        $ok = Read-Choice '继续? [Y/n]' 'y'
        if ($ok -like 'n*') { continue }
        Write-Host '  启动中（就绪前通常 5-6 分钟，下面每 15 秒一行进度）...' -ForegroundColor DarkGray
    }

    $script = if ($mode -eq '27b') {
        Join-Path $repo 'start_qwen38_27b.ps1'
    } elseif ($mode -eq 'qwen4') {
        Join-Path $repo 'start_qwen4_35b.ps1'
    } else {
        Join-Path $repo 'start_qwen38_flash_next.ps1'
    }
    $launcherTimeout = if ($mode -eq '27b') { '480' } elseif ($mode -eq 'qwen4') { '900' } else { '720' }
    $argv = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $script,
        '-Port', $port, '-Gpu', $gpu, '-Force', '-TimeoutSec', $launcherTimeout)
    if ($mode -eq 'host') { $argv += @('-Model', $fp8, '-PleHostRam') }
    if ($mode -eq 'ram') { $argv += @('-Model', $fp8, '-PleRamCache') }
    if ($mode -eq 'qwen4') { $argv += @('-MaxLen', $qwen4MaxLen) }
    if ($preview -ieq 'y') { $argv += '-DryRun' }
    Write-Host ('> powershell ' + ($argv -join ' ')) -ForegroundColor DarkGray

    if ($preview -ieq 'y') {
        & powershell @argv
    } else {

        Start-And-Watch -argv $argv
    }

    Write-Host ''
    Read-Host '按回车返回菜单' | Out-Null
}
