# Qwen4-35B-A3B-FP8 在本机（Windows + 单张 GA100）跑通记录

checkpoint `D:\models\Qwen4-35B-A3B-FP8`（56.03 GiB，33 分片），本树 `qwen4_exp`
架构，`start_qwen4_35b.ps1` 是启动入口。全部数字为实测，环境：A100 80GB PCIe
（122 SM，cc 8.0，79.98 GiB，HBM 1512 MHz）、驱动/KMD 610.88、16 逻辑核、64 GiB RAM。

## 0. 启动

```powershell
cd D:\code\vllm-windows
.\start_qwen4_35b.ps1                      # :8100，1M 上下文，MTP3，文本模式
.\start_qwen4_35b.ps1 -MaxLen 262144       # 并发约 3 倍
.\start_qwen4_35b.ps1 -WithVision          # 保留视觉塔（KV 少约 1.5 GiB）
.\start_qwen4_35b.ps1 -BatchedTokens 8192  # prefill +5~7%，KV -3.5%
.\start_qwen4_35b.ps1 -DryRun              # 只打印 argv
.\stop_vllm.ps1 -Port 8100                 # 停
```

菜单入口：`start_server.bat` / `serve_menu.ps1` 的 **[5]**。启动器在
`_dev\bin\_qwen4_35b_serve.ps1`，日志在 `_dev\out\logs\qwen4-35b-a3b_*.log`。
`_start_vllm_service.ps1` 会等 `/health` 再返回，超时 `-TimeoutSec 900`。

CLI 传 JSON 的坑：`_start_vllm_service.ps1` 用 `powershell.exe`（5.1）起子进程，
5.1 把参数交给 CRT 解析时不会转义内层引号，`--speculative-config '{"method":"mtp"}'`
会变成 `{method:mtp}` 被 argparse 拒绝；脚本里 `ConvertTo-CliJson` 在 5.1 下预转义
（pwsh 7 下不转义，否则会反过来破坏）。

## 1. 三个必须满足的条件

| 条件 | 不满足时 |
|---|---|
| `config.json` 里四个名字改成 `qwen4_exp*`（`architectures`/`model_type`/`text_config.model_type`/`vision_config.model_type`） | 本树只注册 `qwen4_exp*`，发布名 `qwen4_moe*` 直接“Unrecognized model” |
| `--tokenizer <model>\tokenizer-compat` | 原生 tokenizer 是 tiktoken 后端、无 chat template、需 `trust_remote_code`；compat 是 fast tokenizer，token id 完全一致（4 条含 `<think` 边界对比过），带 `chat_template.jinja` |
| `VLLM_USE_FLASHINFER_SAMPLER=0` | flashinfer 会用 ninja/nvcc JIT 采样模块，PATH 里没有工具链时 `run_ninja` → `FileNotFoundError [WinError 2]`，引擎在 `compile_or_warm_up_model` 里死掉 |

另外：**必须走本树，不能用 `.venv` site-packages 里 2026-09-26 的旧拷贝**
（`0.29.1.dev0+g13e844c86`）。旧拷贝加载这个 checkpoint 时报
`ValueError: There is no module or parameter named 'layers.1.ple.kv_proj'`——它只认识
融合的 `kv_proj`，本树已经拆成 `key_proj` + `value_proj`。启动脚本因此显式设
`PYTHONPATH=D:\code\vllm-windows`。

## 2. 显存与上下文

权重 37.8 GiB 上卡（`lm_head` 0.947 + embed 0.947 + vision 0.832 + MTP 0.826 +
语言层 52.44 GiB 中的线性层……按 EP=1 逐层放置），PLE n-gram 表 19.07 GiB 钉在
主机内存（`cpu_offload=True`），视觉塔 0.83 GiB。

| 配置 | KV 池 | 每 token |
|---|---|---|
| 8192 ctx，0.95，带视觉塔（首轮） | 832,210 | 45.2 KiB |
| 1M ctx，0.90，带视觉塔 | 1,374,683（Linux 同档） | 23.2 KiB |
| **1M ctx，0.90，`--language-model-only`** | **1,495,269**（`--max-num-batched-tokens 8192` 时 1,442,840） | 23.2 KiB |

1M 请求并发 1.43x（8192 切片时 1.38x）。每 token 开销与 Linux 完全一致，
早先“上下文小很多”是 `--max-model-len 8192` + `--mamba-cache-mode align` 的
mamba 组块数造成的，不是平台差异。

## 3. 速度

| 配置 | Windows | Linux（`170hxunlock/logs`） |
|---|---|---|
| 关 graph、无 MTP | 106 tok/s | 122（245 §1） |
| MTP3 | 144.9 tok/s | 161–209 |
| **MTP3 + `index_share_for_mtp_iteration`** | **162.1 tok/s** | 190/208/185（245 §9） |
| 4 并发 × 512 聚合 | 364.9 tok/s | 411–452（252） |
| prefill 3.1k / 6.3k / 12.5k prompt | 12.8k / 14.6k / 14.1k tok/s | 3k→12k（252）、13.7k→14k（245） |

结论：decode 剩约 1.2x 的 Windows 固定开销（WDDM 提交），prefill 与 Linux 持平。
prefill 上到 ~89 TFLOP/s ≈ 25% MFU 就到头了——GA100 没有 FP8 tensor core，
FP8 权重只能走 Marlin weight-only 反量化到 bf16 GEMM。

`--max-num-batched-tokens 8192` 实测 +5~7% prefill（≥3k prompt），代价 KV −3.5%；
800 token 以下的短 prompt 反而 −6%。

## 4. 试过但走不通

| 尝试 | 结果 |
|---|---|
| `--gdn-prefill-backend flashinfer` | `qwen_gdn_linear_attn.py:129-146` 只对 sm90/sm100/sm120 开放，sm80 上 auto 必然回落 Triton/FLA |
| `--moe-backend triton` | `ValueError: FP8 MoE backend TRITON does not support ... GroupShape(row=128, col=128)`，块量化 FP8 在 sm80 只有 Marlin |
| torch.compile | 本树对 Qwen4Exp 默认置 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，强制 `CompilationMode.NONE`；Linux 同样 14k，说明不是缺口 |
| `VLLM_MARLIN_INPUT_DTYPE=int8` | 只服务 int4 权重（W4A8），FP8 blockwise 没有对应 kernel |

## 5. 已知噪音

- 批组合不确定：同一 greedy 请求在不同 batch 槽位输出可能不同，单条重复稳定；
  `VLLM_BATCH_INVARIANT=1` 可消除，代价是慢。
- `vllm._deepselect_C` 缺失 → QSA indexer 走 fallback，不影响正确性。
- `tokenizer-compat` 没有 `config.json`，启动时会有两条 `Error parsing config` 重试，
  随后正常；`--served-model-name` 也因此必须显式给。
