# merlin-engine 调研：哪些优化值得搬进本树（2026-11-06）

对象：<https://github.com/halt95/merlin-engine>（只读，浅克隆在 `D:\code\_scratch\merlin-engine`，
HEAD `dfd8d7b`），对照本仓库（2 × CMP 170HX 64 GB、PP2、Windows/WDDM、无 P2P、PCIe Gen2 ×8、
`block_size 1680`、DFlash2 默认前门）。

结论先行，细节在后；每条结论都带文件/行号或本仓库实测出处。

## 0. 结论先行

merlin 是 vLLM **0.33** 的 Ampere/Ada fork（torch 2.14、Triton 3.8、FlashInfer 0.7.2，
Linux only，glibc ≥ 2.38），比我们新一个大版本，但它真正值得抄的不是"功能更多"，
而是三处**时机与归属**上的取舍：

1. **KV 主机层只在"块将被回收"时存**（我们现在是写通）。我们实测正在付 prefill −7 % ~ −17 %
   的税；而同一组实测里 `CPU_to_GPU` 回读是 **0 块** —— 但那是单轮压测，本来就没有可恢复的
   场景，所以"回报"我们至今**没测过**。先测多轮，再谈改造
   （[`RECIPE_3BPW_1CARD_VS_WINDOWS_2026-10-28.md:984-1004`](RECIPE_3BPW_1CARD_VS_WINDOWS_2026-10-28.md)）。
2. **等待中的请求要"抱着"它命中的前缀块**（waiter pin + 完成轮 grace pin）。混合模型
   （注意力 + GDN）的前缀命中是**全有或全无**，没人抱就会被别人的调度按 LRU 淘汰，
   下一轮整段重算 —— 我们 262K 一次重算按外推是 50~100 s 量级。
3. **长 prefill 别把解码挤死**。我们已经有粗粒度版本（`prefill_chunk_with_decodes`：
   有人在解码就把 prefill 总预算压到固定值），merlin 是精细版（按每个解码器实际要的
   token 预留，剩下的才给 prefill）。同方向、更少误伤。

另外两条是**实验机会，不是移植**：

1. 27B 换 `FLASHINFER` 后端开 `fp8_e4m3` KV：merlin 在 170HX 上跑通（needles 全对、
   GSM8K-50 48/50），容量估算 +36 % ~ 2×；我们自己的分析是 229K 上下文步成本
   41.7 → ~31 ms（[`SPEED_27B_170HX_2026-10-29.md:544-561`](SPEED_27B_170HX_2026-10-29.md)）。
2. Flash-Next 的 QSA `fp8` KV：管道在我们树里**已经有了**（uint8 缓存 + host scales +
   QSA Triton 内解码），只是没开；merlin 把同款路径在自己那台 170HX 上标的是
   **"⚫ 未测"**，我们走通就是领先。

不建议搬（理由见 §5）：`cache_thrash` 的会话让出/停放（834 行）、RecoverSSM 的 commit graph
与 snapshot ring（依赖 0.33 的 commit 链）、persistent top-k（作者自己说没有加速）、
PLE 盘表与图外进程（我们 112 GiB + 共享 section 已经把表放内存，且实测 RAM 表快 10~16 %）。

## 1. 方法与规模

```powershell
git clone --depth 1 https://github.com/halt95/merlin-engine D:\code\_scratch\merlin-engine
git fetch --depth 1 https://github.com/vllm-project/vllm.git refs/tags/v0.33.0:refs/tags/upstream-v0.33.0
```

merlin 声称的 base `665f43d2cf` **拉不到**（`couldn't find remote ref`），所以所有 diff 以
`upstream-v0.33.0` 为基准。

| 面 | 文件数 | 行数 | 说明 |
|---|---:|---:|---|
| `vllm/` 总 diff | 283 | +51 995 / −2 011 | 实际要读的面（下面各行是它的主要子集） |
| `vllm/merlin/`（新包） | 41 | +17 583 / −0 | 主机 KV 层 14 个模块 ~11.5k、env 注册表（60 KB）、各类辅助 |
| `vllm/v1/core/` | 12 | +4 705 / −134 | `cache_thrash.py` 834、`kv_tier_state.py` 719、`fgpc.py` 166、scheduler +799 |
| `vllm/v1/worker/` | 44 | +7 997 / −380 | `guard_telemetry.py` 2 313、RecoverSSM 三件套、sampler admission |
| `vllm/v1/simple_kv_offload/` | 6 | +1 876 / −85 | 写回层的账本挂在这里（manager +1 014） |
| `vllm/v1/ple_offload/` | 7 | +2 952 / −0 | 图外进程 + 图内信号量 + 协议 |
| `csrc/merlin/` | 9 | +5 112 / −0 | persistent top-k、QSA 辅助核 |
| `tools/merlin/` | 26 | +21 033 / −0 | Linux 启动器 + 预检 + 7 个 model recipe + GPU profile 表；**对我们无移植价值** |

它和我们的关系：同一棵树的不同分叉。我们是从 0.26 期一路移植到 Windows 并加了
RecoverSSM/DFlash2/PLE 主机表；它是从 0.33 出发在 Linux Ampere 上做单机多卡调度与
主机层。**我们的核心其实比想象中更接近 0.33**：`hash_block_size`、`cache_partial_block`、
`enable_partial_hash_hits`、`FreeKVCacheBlockQueue.iter_blocks_after`、
`Request.is_prefill_chunk` / `next_decode_eligible_step` 这些它依赖的原语，我们树上都有。

## 2. 它的硬件矩阵里就有我们这台机器

`merlin:docs/merlin/hardware-matrix.md:41` 有一行 `fn-sm80-64g-x2-pp2`：
**2 × CMP 170HX 64 GB、TP1 × PP2、P2P 关**，BF16 KV 池 1 790 069 token / 479 块、
`max_num_seqs 12`、chunk 2048；FP8 估算 929 块 / 3 475 280 token，状态标 **"⚫ untested"**。
同页还记了他们自己在 170HX 上的坑：

- 首块 prefix hit 死在 copy-on-write：CoW 临时分配 `n_copies × per-rank block`（1.30/1.58 GiB），
  修法是**逐行拷贝、不留临时**（`hardware-matrix.md:176`）。我们树上 CoW 走
  `_apply_cow`（[`single_type_kv_cache_manager.py:451`](../../vllm/v1/core/single_type_kv_cache_manager.py)），
  没有行拷贝原语 —— 值得核一下我们命中率上来之后会不会撞同一堵墙。
- 27B / Super VL 的 `fp8_e4m3` KV 在 sm_80 上**booted**（FlashInfer 后端，needles 全对、
  GSM8K-50 48/50，TP1/TP2/TP4 与 Super VL TP2×PP2 都跑过，`hardware-matrix.md:190`）。
- 社区反向数字：2 × 170HX 上 FP8 KV 容量 +36 %、**解码慢 6~11 %**（`hardware-matrix.md:190`）。

意义：我们想验证的很多假设，他们已经标了"测过/没测"。**"没测"的那些（Flash-Next 的 FP8 KV）
正好是我们树里管道最全的**。

## 3. 查重：我们已有 vs 它有

| 领域 | 我们树里 | merlin | 结论 |
|---|---|---|---|
| 前缀命中粒度 | `prefix_match_unit 16` → 每块 105 个 hash 单元（[`config/cache.py:91`](../../vllm/config/cache.py)、[`kv_cache_utils.py:746-821`](../../vllm/v1/core/kv_cache_utils.py)） | `--prefix-match-unit 64` + `hash_block_size` | 我们更细，**不搬** |
| 部分块 / 尾块 | `cache_partial_block`、CoW、boundary-state offload（[`single_type_kv_cache_manager.py:153-160,427-450`](../../vllm/v1/core/single_type_kv_cache_manager.py)） | 同 + FGPC junction | 打平，**不搬** |
| 等待者 pin / grace pin | **无**（grep 无 `pin_waiting_hit` / `_grace_pins`） | 有，`MAX_PINNED_WAITERS=16` | **缺口，T0** |
| 会话一致让出 + miss 停放 | 无 | `cache_thrash.py` 834 行 | 缺口，但缓（T2） |
| 长 prefill 下的解码 | `prefill_chunk_with_decodes`（固定上限，[`scheduler.py:729-742`](../../vllm/v1/core/sched/scheduler.py)） | `decode_first.py` 174 行（按需预留） | 精细版**已评不采纳**，见 §4.3 |
| KV 主机层 | 有：`OffloadingConnector` + 文件映射 region（pageable）、写通 | 有：写回、units、credits、admission gate | **机制缺口 = 写入时机** |
| PLE | 有：host FP8 表 47.68 GiB（pinned）+ 共享 section + SSD 路径 + host ngram ids（0.34 ms/step） | 有：图外进程、图内信号量、盘表、fault-adaptive 读 | 我们多数更好；唯一亮点是**图内信号量** |
| RecoverSSM | coordinator + align（[`model_states/recoverssm.py`](../../vllm/v1/worker/gpu/model_states/recoverssm.py)），无 0.33 commit 链 | commit graph + snapshot ring + PP deferred commit | 依赖不同，**不搬** |
| 采样器准入 | 无前置校验；worker 里 `raise ValueError` 直接杀 step（[`sample/bad_words.py:44-47`](../../vllm/v1/worker/gpu/sample/bad_words.py)） | `sample/admission.py` 121 行 | **缺口，T1** |
| 编译缓存故障闸 | 无 | `compile_cache_guard.py` 465 行 | **缺口，T1** |
| top-k 核 | 直接调 upstream `_C.persistent_topk` | vendored 确定性版（无加速） | **不搬** |
| FP8 KV | QSA 已声明 `fp8`/`fp8_e4m3` 且 Triton 内解码（[`qsa.py:67-99`](../../vllm/models/qwen4_exp/nvidia/qsa.py)），production 跑 BF16 | 27B 走 FlashInfer 跑通；Flash-Next 未测 | **实验机会，T1** |

## 4. 逐项：值得引入的

### 4.1 T0 — KV 主机层改成"淘汰时存"（写回）

**我们现在怎么错的。** `OffloadingConnector` 每步遍历 `num_scheduled_tokens`，把每个在跑
请求**刚算出来的** token 全部存一份（`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:1500-1531`）。
prefill 一步算几百块，就压几百次 D2H 在关键路径上；Windows 上 region 是 pageable
（§12.7 为躲 IMA 关掉了 `cudaHostRegister`），D2H 还要 CPU 中转。实测 6.9k TTFT
1620 → 1337 ms（−17 %）、29.7k 6300 → 5880 ms（−7 %）、ITL 不变、`CPU_to_GPU` 回读 0。

**merlin 怎么对的。** 每步一次 walker 读分配器**自己的下一次回收**（free 队列 pop 顺序 +
EvictGroups 展开），只存"马上要被回收"的块：

- 对 victim 加**借用引用**（出队），拷贝在后台线程/低优先级流上跑，**发布前**要所有 rank ack
  且源块仍持有它读过的字节；发布后把源块放回 free 队**首**（`merlin:vllm/merlin/kv_host_tier_writeback.py:1-51`、
  `merlin:vllm/v1/core/kv_tier_state.py:423-495`）。
- 请求完成/抢占**不触发**存储（`merlin:vllm/v1/simple_kv_offload/manager.py:2092-2187`）。
- 在飞拷贝有 credits 上限（默认 32 行），且小步分批，不会一次卡一个大 unit。
- 状态按内容查（`DIRTY`/`CLEAN`/`DEMOTING` + content id），相同 key 不等于相同字节，
  避免重复拷或不完整恢复。

**最小改造面（已修正）**：先试了树里现成的 `SimpleCPUOffloadConnector` + `lazy_offload`
（它已有"沿 free 队列游标、存接近淘汰的块"的实现），**不可用**：eager 在
`resolve_block_hashes` 的 `block_size % hash_block_size == 0` 断言上炸（GDN 组 12 vs unit 16），
lazy 在第一个请求 IMA（同一处页大小假设）。
所以只能改原生 `OffloadingConnector`，而它的存储单位是 chunk、free 队列只能给单块，
chunk 原子性得自己做（详见 [`KV_TIER_AB_2026-11-06.md`](KV_TIER_AB_2026-11-06.md) §9，
设计草案 [`KV_TIER_WRITEBACK_DESIGN.md`](KV_TIER_WRITEBACK_DESIGN.md)），
实测代价是 **2~4 天**，不是半天。
税本身也量化了：写 973 MB 换 466 ms（等效 2.09 GB/s），零写入时税为 +0.4 %。
需要的 API 我们全有：`iter_blocks_after`（[`kv_cache_utils.py:486`](../../vllm/v1/core/kv_cache_utils.py)）、
`touch`/`unpin_blocks`（[`block_pool.py:710,754`](../../vllm/v1/core/block_pool.py)）、
`prepare_store`/`complete_store`（[`kv_offload/base.py:293-330`](../../vllm/v1/kv_offload/base.py)）与
worker 侧 `submit_store`（[`kv_offload/base.py:559`](../../vllm/v1/kv_offload/base.py)）。

**这一步已经测完了**（[`KV_TIER_AB_2026-11-06.md`](KV_TIER_AB_2026-11-06.md)）：
tax 随写量线性（29.5K 冷 prefill：th=1 +8.8 %，th=2 写量为 0、+0.8 %）；
把 `store_threshold` 调到 2 只能省税，**不能替代写回** —— 它在 B 组序列里连一次回读都不给
（被挤出的块第一次查时已经没有 KV 可写）。写回只写"正要被淘汰"的块，
既不为常驻块付税，也不漏掉唯一值得回读的那批，所以两件事都得做。

**预期收益**：把 +7 % ~ +11 % 的税（B 组同序列实测；A 组 29.5K 为 +8.8 %）变成 0，
而回读收益不动（24K 会话被挤出后 4,917 → 600 ms，见实测文档）。恢复侧的量级：
262K × ~33 KB/token ≈ 8.6 GB ÷ 3.2 GB/s ≈ **2.7 s**（对比重算：按 29.7k/5.88 s 外推，
262K 是 50~100 s 量级，且注意力部分超线性）。

顺带一条我们已经领先的：现役 DFlash2 配置下我们做过端到端恢复（11 600 / 11 612 cached
tokens，启动器注释里记着），merlin 反过来**明确拒绝** `--kv-ram-cache` + DFlash2
（`merlin:models/flash-next/docs/reference.md:124-125`），理由是 DFlash2 下"一个都没恢复"。
所以 DFlash2 + tier 这条组合我们比它靠前，改造时别把它弄丢。

**风险**：中。坑在 chunk 原子性，不在 API：chunk 的块不是同时被淘汰的，
先淘汰一块就让整 chunk 失效；"单块独立存"会让恢复侧永远拼不齐（`find_longest_cache_hit`
按 chunk 哈希查，缺块即 miss），既不省税也不恢复。必须按 §9 的"整 chunk 一起 touch"做，
并补贪心输出逐 token 一致的用例。引用计数要和 `free()`、CoW、boundary-state 路径对齐。

### 4.2 T0 — 等待者 pin + 完成轮 grace pin

**问题。** 混合模型的前缀命中要求每个 group 都命中；等待中的请求不持有块，别的请求一调度
就按 LRU 把它的块淘汰，于是下一轮整段重算。merlin 的 `pin_waiting_hit` 给等待请求的每个
非空命中块加引用（最多 16 个等待者、扫描窗口 32），完成轮保留最近 ≤16 轮（grace pins），
当某次命中已经落在 prompt 的两个 hash 单元内时释放。实测 8 × 131K 超额订阅复用 **74.7 %**，
12 × 80K **82.1 %**；32K follow-up TTFT 5.78 → 0.315 s（MTP off，4 × 3090）。

**最小改造面**：`kv_cache_manager.py` 两个 dict + `pin/release` 方法，`scheduler.py` 三个调用点
（admission 前 pin、调度后 release、abort/free 时 release），启动打一行日志。~150~200 行。

**风险**：中低。引用计数必须和 `free()`、CoW、boundary-state 路径一致；我们的
`finalize_partial_tail_offloads` 会改块表，pin 要在它之后。

**怎么验**：两条会话共享 131K 前缀，A 在跑、B 在等，再插一条 262K 冷 prefill 把池挤满；
对比 B 的 follow-up 命中 token 数与 TTFT。判读：命中 ≥50K 且 TTFT 降 ≥30 % 视为成立。

### 4.3 T0 — decode-first 的按需预留

> **2026-11-07 已评：不采纳，代码已删。** 在这台机器上按构造不可能触发：
> `block_size=1680` + `mamba_cache_mode=align` 让 prefill chunk 的最小粒度就是 1680 token，
> 预算 2048 永远剩 368，排在后面的解码每步都分得到（实测间隔正好一个 step = 345 ms，从不被跳过）；
> 真把 chunk 压到 1680 以下又被 Mamba 对齐 round 到 0，触发 `kept_prefill`。实测 knob 一次没触发，
> 80K prefill 期间解码 49.68 → 2.90 tok/s，掉速来自**每步时长**而非分配。
> 详见 [`DECODE_FIRST_DESIGN_2026-11-07.md`](DECODE_FIRST_DESIGN_2026-11-07.md)。

我们有粗粒度版本：有人在解码时把 prefill 总预算压到 `prefill_chunk_with_decodes`
（[`scheduler.py:729-742`](../../vllm/v1/core/sched/scheduler.py)），误伤是"解码只有 1 行也要压全预算"。
merlin 的版本先算每个合格解码器**实际要的** token（含 MTP/DFlash2 verify 行），
把 prefill chunk 限到 `budget − reserved`；限额不够它前进时（budget 用尽、或 Mamba 对齐切分
round 到 0）就**放弃收紧**（`kept_prefill` 计数），绝不饿死 prefill。

**最小改造面**：`decode_first.py` 174 行 + 在 `_fair_prefill_budget` 里减掉 `reserved`（10~20 行）

- env 注册。估计 60~100 行。

**实测代价**（他们自己的数）：冷 64K~128K prefill 期间，其它会话保住 **28 %** 解码速度
（关闭时 10 %），代价是冷 prompt 的 TTFT **×2**。

**风险**：输出非逐 token 一致（chunk 边界变了），必须 opt-in；fairness 要看。

### 4.4 T1 — 27B 换 FlashInfer 开 FP8 KV（实验，不是移植）

我们的结论曾经是"sm_80 上 fp8 KV 没路"：FA2 拒绝（要 FA3/SM90+）、`TRITON_ATTN` 要 SM89+，
只能 uint8 + 软件 e4m3 解码，229K 上下文 41.7 → ~31 ms（−25 %，当时是推算）。
merlin 的答案是**换后端**：FlashInfer 在 sm_80 上支持 `fp8`/`fp8_e4m3` KV，他们在 170HX 上
把 27B 跑通了（needles 全对、GSM8K 48/50）。我们树里 FlashInfer 后端也是 sm_80 可用
（[`flashinfer.py:510-519`](../../vllm/v1/attention/backends/flashinfer.py) `>= SM80`，
[`:506-508`](../../vllm/v1/attention/backends/flashinfer.py) 支持 head_size 256，
[`:415-421`](../../vllm/v1/attention/backends/flashinfer.py) 声明 fp8），Windows 侧用的是我们自己的
`flashinfer 0.6.11.post3` 轮子（`requirements/cuda.txt:22`）。

**要做的**：`start_server.ps1` 有 `-AttnBackend` / `-KvDtype`，但 170HX 包装脚本没透传
（`start_qwen38_27b_170hx.ps1` 两者都没有），先加两行；然后
`-AttnBackend FLASHINFER -KvDtype fp8_e4m3` 起一个旁路端口，跑 3 件事：needles、GSM8K-50、
229K 上下文步时间 + 池大小。scale 需要 per-tensor K/V（merlin 读 checkpoint 里的
`qsa_kv_scales.json`；FlashInfer 路径要用 `--calculate-kv-scales` 或 checkpoint 自带）。

**风险**：中。Windows 上 FlashInfer 的 JIT、CUDA graph、DFlash2 verify 与 hd256/GQA 的组合
都没在 27B 上验过；社区数字说 2 × 170HX 上 FP8 KV 解码慢 6~11 %（容量 +36 %），
与"−25 % 步成本"方向相反，所以**必须自己测**。

### 4.5 T1 — Flash-Next 的 QSA FP8 KV（我们比它靠前）

QSA 后端在我们树里已经声明 `fp8`/`fp8_e4m3`，实现是"uint8 缓存 + 写时用 per-tensor scale 量化 +
QSA Triton 核里解码"，并明确绕开了 flash-attn 的 fp8 探测（[`qsa.py:67-99`](../../vllm/models/qwen4_exp/nvidia/qsa.py)）。
merlin 的同款路径在**我们这台机器上标的是 ⚫ 未测**，他们 QSA 注释也写 "not tested on SM80"。
所以：走通就领先，走不通也只是回到 BF16。

**成本**：半天 + 一次质量评测（needles、GSM8K-50、长上下文召回）。先确认 scales 来源，
再 `-KvDtype fp8_e4m3` 起旁路端口，比池大小与 262K TTFT/ITL。

### 4.6 T1 — 采样器准入闸

一个 `bad_words` 超限的请求会在 worker 的 `execute_model` 里 `raise ValueError`
（[`sample/bad_words.py:44-47`](../../vllm/v1/worker/gpu/sample/bad_words.py)），整个 step 失败、
EngineCore 走 fatal —— Windows 上重启代价是分钟级。merlin 的 `sample/admission.py`（121 行）
在 EngineCore 里用**同一组上限**做前置校验，按单请求错误结束。我们有 `FinishReason.ERROR`
路径（[`core.py:2038`](../../vllm/v1/engine/core.py)），缺的只是这个前置校验 + 一个 hook。

### 4.7 T1 — 编译缓存故障闸

465 行：粘性 CUDA 故障（IMA 等）发生时往编译缓存目录写 fault marker，下次启动把整个目录
移到 `.merlin-quarantine/`，AOT 产物带 `model.sha256` 边车。Windows 没有 `flock`，
需要一个 `msvcrt.locking` 版本；marker 与 digest 部分照搬。我们有 IMA 史（§12.7），
一个被污染的 compile cache 会让 fork 反复崩在启动 —— 这项买的是"少掉一小时排查"。

## 5. 不搬 / 触发条件

| 项 | 为什么不搬 | 什么情况下再看 |
|---|---|---|
| `cache_thrash.py` 会话让出 + miss 停放（834 行） | 需要"谁在等、让谁"的全套记账；我们 2 卡队列浅，120 s 停放可能只是把排队变长 | 4.2 落地后，若并发 > 池容量的负载复用率仍 < 50 % |
| FGPC junction（166 行） | 27B 没有 Mamba 组；Flash-Next 上 merlin 自己也默认关 | 有共享 system prompt 的多会话 Mamba 负载 |
| RecoverSSM commit graph / snapshot ring | 依赖 0.33 的 commit 链（`prepare_commit_plan_kernel` 等），我们树没有；PP2 只有 1 个 in-flight step | 我们升到 0.3x 的 commit 链之后 |
| persistent top-k | 作者自己说没有加速，只买到确定性与长度钳制；我们已调 upstream `_C.persistent_topk` | 需要 bit 级可复现 top-k |
| PLE 图外进程 / 盘表 / 图内信号量 | 我们 112 GiB + 共享 section 已经把 47.68 GiB 表放内存，实测 RAM 表比 SSD 快 10~16 %；host ids 0.34 ms/step 已经很好。他们的盘模式自身也要付 +1.8~2.3 % 解码、冷 262K TTFT +7~16 % | 图内信号量可以单独看（去掉一个 graph break，估计 1~2 %）；内存不够时再考虑盘表 |
| `guard_telemetry`（2313 行，12 站点） | 要在 QSA/GDN 核里插桩，工作量大 | 再出现无法定位的 IMA |
| `draft_bounded_plan.py`（235 行，纯 numpy/torch） | 前提是 draft 步真走 FlashInfer 且每次 `seq_lens.cpu()`（[`flashinfer.py:1411-1412`](../../vllm/v1/attention/backends/flashinfer.py)） | 4.4 换到 FlashInfer 之后顺带看 |
| P2P all-reduce / swarm 会话上限 / sm8x small-q 补丁 | 4 × 3090 P2P 专属；sm8x 补丁是 **sm_86** 专属且要打补丁的 FlashInfer 0.7.2 | 不适用 |
| mlock / `MADV_*` / `mincore` | Linux 专属；Windows 上 pin 预算只有 ~53~57 GiB | 不适用 |
| YaRN > 262K / Marlin W8A16 / QSA scratch reserve | 量化栈与目标上下文不同 | 不适用 |

## 6. 建议顺序

**本周（都是"先测再改"）**

1. ~~tier 的两组测量~~ **已测**（[`KV_TIER_AB_2026-11-06.md`](KV_TIER_AB_2026-11-06.md)）：
   税的斜率随写量线性（29.5K 冷 prefill：th=1 +8.8 %、th=2 +0.8 %），
   收益是 24K 会话被挤出后回读 23,520 token，follow-up TTFT 4,917 → 600 ms（8.2×）。
   落在"做写回"那一格；且 `store_threshold=2` 不能替代写回（它放弃的正是被淘汰块的恢复）。
   → 直接进 4.1。
2. **等待者 pin**（4.2，1~2 天）：先只做 waiter pin，不做 grace pin；用 §4.2 的双会话实验验。
3. **decode-first**（4.3，半天）：~~直接搬 `decode_first.py`，挂在 `_fair_prefill_budget` 上，
   默认关，和现有 `-PrefillChunkWithDecodes` 对比。~~ **已删，不采纳**（见 §4.3 开头的实测结论）。
4. **准入闸 + 编译闸**（4.6/4.7，各半天）：纯防御，无性能风险，先上。

**下周（实验性质的，允许失败）**

1. **27B FlashInfer + FP8 KV**（4.4）：先补两行透传，跑 needles/GSM8K/步时间。
2. **Flash-Next QSA FP8 KV**（4.5）：走通即领先 merlin 的矩阵。
3. 视 5/6 结果决定要不要看 `draft_bounded_plan.py`。

**先不做**：`cache_thrash` 的让出/停放、FGPC、RecoverSSM 图、guard telemetry 全量。

## 7. 附录

- 复现 diff：`git diff --dirstat upstream-v0.33.0 HEAD`、`git diff --numstat upstream-v0.33.0 HEAD -- vllm/v1/core`。
- 我们的 tier 现状：`vllm/v1/kv_offload/cpu/{gpu_worker,manager,shared_offload_region}.py`；
  启动器 `_dev/bin/_flashnext_struct_serve.ps1:406-417`（`-KvOffloadGb` → `OffloadingConnector`）。
- 我们的替代连接器（有 lazy 模式，但用 pinned CPU 张量，Windows 上和 PLE 表抢 pin 预算）：
  `vllm/v1/simple_kv_offload/manager.py:227-237`、`vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py:93`。
- 全量对照记录：[`FORK_CMP170HX_SURVEY_V2_2026-10-22.md`](FORK_CMP170HX_SURVEY_V2_2026-10-22.md) 的分层模板
  （T0/T1/T2 按价值/成本分档）本文沿用。
