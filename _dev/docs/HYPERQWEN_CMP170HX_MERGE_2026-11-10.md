# HyperQwen-CMP170hx 有什么可以合进本项目（2026-11-10）

调研对象：<https://github.com/aiultrayang/HyperQwen-CMP170hx>（下称 **HQ170**），
即 `syv-ai/HyperQwen` 的 CMP 170HX 分支：vLLM **0.32.0** + 约 50 条补丁 + KVarN，
外加只有它才有的三样东西 —— `opt-170hx/` 内核调优、GA100 必需修复、64 GiB 上下文配置。

本地两套栈：

| 服务 | venv | vLLM | 携带补丁 | 这次怎么处理 |
| --- | --- | --- | --- | --- |
| `Qwen3.8-27B-W4A16-AutoRound-fast` + DFlash2 | `.venv` | `0.29.1.dev0+g13e844c86` | 12 条（`port_wsl_patches.py --site`） | 逐项比对 + 实测 + 合入一条 |
| `Qwen3.8-Flash-Next-AutoRound-3bpw-MTP` | `.flashnext-root\.venv` | `0.1.dev21672+g4faed433c` | 0 条（只有几个没人读的 env 声明） | 只判定适用性 |

判据只有两条：**能不能落到我们的两条服务路径上**，**落到之后这张卡上有没有变快**。
所以下面每一项都带一个本地测量或一个本地证据文件，不引它的结论。

## 0. 结论

1. **能合、且实测有收益的只有一条：`opt-170hx` 对 split-KV verify 内核的形状调优，
   只对 27B 生效。已合入。** 单流长上下文每层快 **24–26%**，端到端每步
   **−3.7%**（32K）/ **−9.6%**（115K）；批量 C2–C8 还有 2%~6%，不如 C1 稳（§3.4）。
2. **但它不能照抄。** HQ170 的规则是"D>128 一律 8 warps"，我们拆成 tile × warps
   的 2×2 逐批大小量了一遍：8 warps 只在**一个 CTA 占一个 SM**时赚，C2 起就亏
   （32K/C2 上比 4 warps 慢 12%，C8 慢 10%）；而 HQ170 用的 32-token tile 配 8 warps
   在 C2 上是 **+67%**。最后落地的规则是"tile 64 恒定 + warps 跟网格走"（§3.3）。
3. **对 Flash-Next 不适用，而且是结构性的**：Flash-Next 的 12 个全注意力层是
   `qwen_sparse_attention`（QSA），走 `vllm/models/qwen4_exp/nvidia/qsa.py` 自己的
   Triton 内核，"FA2 never runs over this cache"（源码原话）。`opt-170hx` 修的是
   FA2 在多 query 时只起 `num_reqs × Hkv` 个 CTA 的问题，这块代码在 Flash-Next 上
   根本不执行。它的真瓶颈是**接受长度**（c1 1.49–2.08 token/步），不是步时。
4. HQ170 里唯一和 Flash-Next 沾边的可移植项 `gdn-ba-pad-small-m`（3090 上 cuBLAS
   在 M=2..4 挑到慢内核，pad 到 5 行换 −4.8% 步时）**在这张卡上被我们的微基准证伪**：
   GA100 的 cuBLAS 在这个形状上没有悬崖（§6.1）。省了一次移植。
5. 剩下的价值不在"合并"，在**立项**：`dflash2-lookup-drafting`（从上下文 n-gram
   起草，复述型负载 7.83→15.0 token/步）、int8 KV 的 verify 内核（本仓 FLASH_ATTN
   后端今天连这个 dtype 都不接受）、`pthfa`/KVarN。见 §5。
6. **顺带挖出一个每次启动都在付的账**：把新开关从 torch.compile 缓存键里摘出去的
   时候发现，`VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME`（每个进程随机一个 uuid 的共享内存
   段名）也在键里，于是**任何一次启动都不可能命中编译缓存**，每次白烧 ~101 s
   （backbone 77 s + dflash_head 20 s + selector 4 s）。摘掉它之后才第一次出现缓存命中，
   同配置第二次启动 302 s → **134 s**（§3.2）。这条和 HyperQwen 无关，但它比本次合并的
   那条内核调优值钱得多。

## 1. 两边的交集与差集

HQ170 相对 `syv-ai/HyperQwen` 上游只多三件事：`opt-170hx/`（四个 vLLM 文件 + 两个
env）、`VLLM_MARLIN_REPACK_STAGED=1` + `expandable_segments:False`（GA100 的 Xid 31
规避）、64 GiB 上下文配置。约 50 条补丁的其余部分来自上游。

我们这 12 条里，有 8 条就是这个上游系列（第二批按 3090 视角重新分诊时移植的），
见 `_dev/docs/WSL_PATCH_PORT_PERF.md`：`marlin-int8-layer-select`、
`marlin-int8-negative-scales`、`marlin-repack-staged-sm80`、
`sampler-small-topk-fast-softmax`、`spec-decode-attn`、`prefill-attn-int8`、
`vllm-pr50021-gdn-spec-bounds`、`mamba-chunked-prefill-align`。

版本差是这次调研的主要噪声：HQ170 是 0.32.0，我们的 27B 是 0.29.1。**同名补丁 ≠
同一份代码** —— 这正是本轮收获的来源：我们 2026-09-20 移植的是 0.28 时代的
`spec-decode-attn`，HQ170 在 2026-11-07 为这张卡又改了它的启动形状。

## 2. 逐条比对

| HQ170 项 | 是什么 | 我们的状态 | 判定 |
| --- | --- | --- | --- |
| **opt-170hx/spec_decode_attn.py** | KV tile 64@D=256、D>128 用 8 warps | 内核在 `.venv`，但是 0.28 形状（tile 32 / 4 warps） | **合入，已实测**（§3） |
| opt-170hx/envs.py | `VLLM_SPEC_ATTN_NSEG` / `_MIN_BATCH` | 无 | 部分合入：`_TILE` / `_WARPS` / `_NSEG` / `_DEBUG`（§3.2） |
| opt-170hx/flash_attn.py · triton_attn.py | 按 batch 大小门控 split-KV | 无门控（总是走） | **不合**：他们自己把 `MIN_BATCH` 设成 0 才拿到 C1 收益（§6.2） |
| `spec-attn-smem-fit` | 共享内存不够时 tile 减半并记住 | 无 | 合入（兜底，sm80 上不触发） |
| GA100：`VLLM_MARLIN_REPACK_STAGED=1` | repack 暂存缓冲，规避 Xid 31 | 已有；当初实测零收益 | 已有 |
| GA100：`expandable_segments:False` | 分配器 | 已有（两个启动器） | 已有 |
| `spec-decode-int8-kv` | int8 per-token-head KV 上的 split-KV verify | 无；且 FLASH_ATTN 后端不接受该 dtype | 立项（§5.2） |
| `int4-kv-per-token-head` | int4 KV + DFlash2 drafter | 无 | 立项，依赖上一条 |
| `dflash2-lookup-drafting` | 从请求自身历史做 n-gram 起草 | 无 | 立项（§5.1），两个模型都吃 |
| `gdn-ba-pad-small-m` | GDN `in_proj_ba` 在 M=2..4 时 pad 到 5 行 | 无 | **不合**：本卡无此悬崖（§6.1 实测） |
| `sampler-small-topk-fast-softmax` | 免排序 top-k/top-p + 多块行 softmax | 已有 | 已有 |
| `prefill-attn-int8` | hd256 int8 prefill | 已有，默认关（本机实测无收益） | 已有 |
| `marlin-int8-negative-scales` / `-layer-select` | AutoRound 负 scale + 按层选 W4A8 | 已有 | 已有 |
| `qwen3_5-embed-quant` | 给 token embedding 传 `quant_config` | **我们的 checkpoint 已经是**（`lm_head` 4bit、`embed_tokens` 8bit），补丁也在 | 已有 |
| `qwen3_5-mtp-draft-vocab` | 40k 草稿词表 | **已有**：checkpoint 带 `mtp_draft_vocab_ids.pt` + `fix_qwen3_5_mtp_draft_vocab.py` | 已有 |
| 16-bit recurrent state | `--mamba-ssm-cache-dtype float16` | 已有（`start_server.ps1`） | 已有 |
| `pthfa`（int8 KV 的 CUDA 后端） | 独立扩展，读 int8 per-token-head cache | 无 | 立项，需 MSVC+nvcc 本机编译 |
| KVarN | KV 量化 + 长上下文后端 | 无 | 立项，工程量大 |
| `lsa`（Latent Sparse Attention） | 稀疏长上下文 prefill 插件 | 无 | 不推荐：他们自己的结论是 3090 上 decode 平局，只有 >100k prefill −13% |
| `triton-spec-attn-fp8-kv` | per-tensor fp8 KV 上的 verify（TRITON_ATTN，sm89+） | 无 | 不适用：sm80 不开 fp8 KV 门（`SPEED_27B_170HX` §12 已记录） |
| `marlin-tune-table` | 本地可调 Marlin 扩展的接线 | 无 | 立项（要本地编译），潜在收益不明 |
| `vision-tower-cpu-offload` | 视觉塔权重放主机内存 | 无 | 不适用：32 GB 卡的手段，我们是 64 GB |
| `offload-wsl2-devptr` | WSL2 上的 CPU offload 设备指针 | 无 | 不适用：我们在 Windows 原生 |
| `hybrid-sw-block-promote` | 草稿 SW 层的 block 提升 | 无 | 不适用：27B 没有滑动窗口层（`layer_types` = 48 linear + 16 full，`sliding_window` 为空） |
| `mamba-align-checkpoint-order`、`xgrammar-spec-terminated`、`sse-keep-alive`、`dflash2-backport`、`vllm-pr54282` | 上游已吸收 | — | 已在 0.29 / 我们的补丁里 |

## 3. 已合入：verify 内核的形状（27B）

### 3.1 为什么我们的形状正好落在最差档

`_plan()` 按 query 行数选形状，而 27B 的几何是 24 个 query 头 / 4 个 KV 头（G=6），
DFlash2 每步 7 个草稿（q_len=8），于是**一行请求 = 48 个 query 行 → `block_m=64`**。
0.28 的两条规则在这个 `block_m` 上同时选到坏的一侧：

```python
warps = 8 if block_m >= 128 else 4                  # block_m=64 -> 4 warps
tile  = 64 if (block_m <= 32 or D <= 128) else 32   # D=256 -> 32-token tile
```

D=256 时累加器 `acc[64, 256]` 是 16384 个 fp32，4 个 warp（128 线程）就是**每线程
128 个寄存器只为累加器**，必然溢出到本地内存；32-token tile 又让 KV 段多走一倍轮数。

`VLLM_SPEC_ATTN_DEBUG=1` 在真机上确认了这就是生产路径：

```text
[spec-attn] num_reqs=1 qlen=8 G=6 D=256 plan block_m=64 qt=10 ntile=1 warps=8 tile=64 nseg=16
```

（`num_reqs=8 qlen=8` 的批量步、`qlen=6/9` 的 warmup 形状也都落在 `block_m=64`。）

### 3.2 改了什么

新增 `_dev/patches/spec_attn_170hx/spec_decode_attn.py`（内核全文，唯一真源）与
`_dev/patches/apply_spec_attn_170hx.py`（安装 / `--check` / `--revert`）：

| 改动 | 说明 |
| --- | --- |
| `_auto_tile()`：新增 `D == 256 and block_m <= 64 → 64` | HQ170 原样。GA100 每 block 163 KB 共享内存装得下（约 104 KB） |
| `_warps()`：8 warps 仅在**一趟能铺满**时用 | 我们的规则，不是 HQ170 的。`ctas = num_reqs × ntile × Hkv × nseg ≤ SM 数` 才用 8，否则 4（§3.3 就是这条的证据） |
| `VLLM_SPEC_ATTN_TILE` / `_WARPS` / `_NSEG` | 强制覆盖（0 = 自动）。**让 A/B 变成重启而不是改代码** |
| `VLLM_SPEC_ATTN_DEBUG` | 每秒一行解析出的启动形状 |
| `OutOfResources` → tile 减半并记住 | HQ170 的 `spec-attn-smem-fit`，给小共享内存的卡兜底 |
| 没采用：HQ170 的 `_segments()` 自适应段数 | 他们自己的 A/B 里自适应在 C8 比固定 16 慢 4.6%；我们 C1 时 `1×4×16 = 64` 个 CTA 已经够铺 74 个 SM，故不做默认 |

同时把 `_dev/patches/wsl/spec-decode-attn.patch` 里 `spec_decode_attn.py` 那一节按新文件
重新生成（`git hash-object` 的 blob 号 + 行数），否则 `port_wsl_patches.py --site` 会判成
`conflict` 并在启动时重打一次，把调优覆盖掉。现在 `--check` 报 `applied`。

> **这几个开关与编译缓存。** 它们注册进 `envs.py` 就进了 `compile_factors()`，一开始
> 每换一个值都要冷编 ~77 s。它们只选一次 Triton 启动形状、或打开一行打印，而启动形状
> 是每次开机重新 CUDA graph capture 的，所以 `BLOCK_M`/`TILE`/`WARPS`/`NSEG`/`DEBUG`
> 五个都进了 `_dev/patches/fix_compile_key_knobs.py` 的剥离列表（启动时自动跑）。
> `compile_factors()` 的摘要现在在 tile/warps/nseg 取三组不同值时都是
> `391062ed2a1fdee1`，`VLLM_SPEC_ATTN_*` 一个都不在里面。
>
> **顺着这条线挖出来的账，比内核调优本身值钱。** 验证"两臂是否落到同一个
> `torch_compile_cache` 目录"时发现：**同一个配置连开两次也落不到同一个目录**。继续追，
> 两个空进程算出来的 `compile_factors()` 摘要就不同，逐键 diff 出来是
> `VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME` —— 默认值 `VLLM_OBJECT_STORAGE_SHM_BUFFER_<uuid4>`，
> **每个进程随机一个**（mm_processor 的共享内存段名，和计算图毫无关系），却被哈希进了
> 缓存键。后果是这张卡上**从来没命中过**编译缓存，每次启动固定白烧 ~101 s。把它也摘掉后：
>
> | | 摘之前 | 摘之后 |
> | --- | ---: | ---: |
> | `torch_compile_cache` 目录 | 每次不同 | 两次相同（`b1191a26ee`） |
> | backbone | 重编 77.0 s | 28.1 s（AOT 仍报 source changed，见下） |
> | dflash_head | 重编 19.9 s | 直接加载 **1.9 s** |
> | dflash2_candidate_selector | 重编 4.2 s | 直接加载 **1.0 s** |
> | 启动时编译合计 | **~101 s** | **~31 s** |
> | 冷启动到 /health（同配置第二次） | 302 s | **134 s** |
>
> backbone 那条还留个尾巴：日志说 `Compiling model again due to a load failure ...
> reason: Source code has changed`，但同一目录里 Inductor 的图缓存其实命中了
> （`Directly load the compiled graph(s) ... took 4.5 s`），也就是 AOT 的"源码没变"
> 校验在误报。再省 ~28 s/次启动的下步是拿 `VLLM_LOGGING_LEVEL=DEBUG` 看
> `_verify_source_unchanged` 到底认哪个文件变了。
>
> 另外两件顺带的事：那个脚本原来一见到 marker 就报 `already patched`，名字列表后来增加
> 时旧块永远不会更新（这次正是靠改成"整块重写"才没漏）；它还会对着**已经忽略**的树报
> `WOULD`。查了 Flash-Next 的 venv（0.1.dev21672）：那个 uuid 上游早修了，它已经在
> `ignored_factors` 里，两个进程的 `compile_factors()` 摘要都是 `b8f1ffabf3aaacdb`、
> 键里没有它 —— **那边不用改**，是脚本的提示误导。现在脚本会先看 `ignored_factors`
> 再决定，对它是 `OK ... nothing to strip`。
>
> **调试打印的坑**：`VLLM_SPEC_ATTN_DEBUG` 原来会 `seqused_k[:n].tolist()`，这是一次
> D2H 拷贝，**CUDA graph capture 期间会直接失败**
> （`Cannot copy between CPU and CUDA tensors during CUDA graph capture`）—— 本次就
> 被抓到一次（冷启动打印掉在 capture 窗口外、热启动掉在窗口内，于是只崩后者）。
> 现在 capture 期间只打形状、不打长度。

### 3.3 形状矩阵：tile × warps × 批大小

HQ170 的 `warps = 8 if (block_m >= 128 or D > 128)` 是**无条件**的。我们把它拆成
2×2 逐批大小量了一遍（`_dev/probe/_spec_attn_170hx_batch_matrix.py`，每层一次 verify
调用，CUDA event 计时，40 次中位）：

32K 上下文，µs/层：

| C | t32w4（旧） | t32w8 | t64w4 | t64w8（HQ170） | 最好 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 382 | 416 | 343 | **292** | t64w8 |
| 2 | **488** | 813 | 399 | 447 | t64w4 |
| 4 | 757 | 1273 | **729** | 873 | t64w4 |
| 8 | 1468 | 2209 | **1400** | 1538 | t64w4 |

128K 上下文，µs/层：

| C | t32w4 | t32w8 | t64w4 | t64w8 | 最好 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1161 | 1252 | 1055 | **857** | t64w8 |
| 2 | 1463 | 2474 | **1390** | 1701 | t64w4 |
| 4 | 2882 | 4911 | **2791** | 3345 | t64w4 |
| 8 | 5727 | 8657 | **5485** | 5944 | t64w4 |

三条读法：

1. **tile 64 到处都赢**（t64w4 在每一行都不比 t32w4 差，C1 上就已经 −10%）。
2. **8 warps 只在 C1 赚**：C2 起亏 12%~22%，因为 C1 是 `1×4×16 = 64` 个 CTA（74 个 SM
   还空着 10 个），一个 CTA 独占一个 SM 时多给 4 个 warp 是真并行；C2 起 128+ 个 CTA
   开始共享 SM，同样的 4 个 warp 变成抢同一批发射端口。
3. **两者是耦合的**：8 warps 配 32-token tile 在 C2 是 **+67%**（488→813）。也就是说
   照抄 HQ170 的 warp 规则而不改 tile，批量场景会塌。

所以落地的规则是 `tile=64` 恒定 + `warps = 8 iff 网格 ≤ SM 数`。实际选出来的形状
与相对旧形状的差（`_dev/probe/_spec_attn_170hx_shipped.py`）：

| 上下文 | C | 选中的形状 | 新 µs | 旧 µs | Δ |
| ---: | ---: | --- | ---: | ---: | ---: |
| 32K | 1 | bm64 tile64 warps8 | 294 | 385 | **−23.7%** |
| 32K | 2 | bm64 tile64 warps4 | 459 | 488 | −6.0% |
| 32K | 4 | bm64 tile64 warps4 | 901 | 949 | −5.1% |
| 32K | 8 | bm64 tile64 warps4 | 1404 | 1490 | −5.8% |
| 128K | 1 | bm64 tile64 warps8 | 863 | 1166 | **−26.0%** |
| 128K | 2 | bm64 tile64 warps4 | 1388 | 1475 | −5.9% |
| 128K | 4 | bm64 tile64 warps4 | 2782 | 2894 | −3.9% |
| 128K | 8 | bm64 tile64 warps4 | 5451 | 5713 | −4.6% |

（绝对 µs 随显卡时钟态漂 5%~20%，同一轮内的比值稳定到 1~2 个点，所以看百分比。
批量那几格又各抽了两轮：C8 稳定在 −5.7%~−6.0%，C2 在 −5.3%~−5.9%，C4 最不稳
（32K 上读到 −5.1% / −3.8% / −1.0%，128K 上 −3.9% / −3.8%），所以批量场景的结论
写成"**+2%~+6%，方向一致但没有 C1 那么大的余量**"更诚实。C1 那两格三轮都在
−23.7%~−23.8% 与 −25.9%~−26.2%，是稳的。）

正确性：`_dev/probe/_spec_attn_170hx_check.py` 用 fp32 参考实现逐元素比对，
tile=32 与 tile=64 的 `max|ours-ref|` 都是 **2e-5**（bf16 量级）。

### 3.4 端到端 A/B（27B，单卡 170HX，GPU1）

`_dev/probe/_ab_spec_attn_170hx.ps1`：同一个启动器、同一份 checkpoint/drafter/钉住的 KV，
只差 `VLLM_SPEC_ATTN_TILE` / `VLLM_SPEC_ATTN_WARPS`；两臂各自冷启动（前缀缓存都从空
开始，`boot ok in 303s / 297s`），`_dev/probe/_step_probe.py` 报每步中位时延。
C1 时新形状选中的就是 t64w8，与 A/B 的"tuned"臂逐位相同。

| 上下文 | 旧形状 step | 新形状 step | Δ step | 旧 tok/s | 新 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K（30,760 token，n=256，2 次） | 26.0 / 25.9 ms | 25.0 / 25.0 ms | **−3.7%** | 117.6 / 115.0 | 129.6 / 133.3 |
| 115K（115,220 token，n=96） | 37.3 ms | 33.7 ms | **−9.6%** | 66.5 | 76.3 |
| 同上一对重跑（第二轮） | 26.0 / 26.0 · 37.5 ms | 25.0 / 25.0 · 33.6 ms | −3.8% / −10.4% | 61.7 | 74.5 |

两步独立的冷启动 A/B 都把 step 差复现到 0.1 ms 以内，所以表里的 Δ 是稳的；
tok/s 那一列不是（见下）。

两点要注意：

- **step 是这里唯一干净的指标**。`_step_probe.py` 不设 temperature，服务端按
  `generation_config`（0.6/0.95/20）采样，所以接受长度每次不同（32K 那两臂
  2.98 vs 3.24 tok/步），tok/s 里混了这层噪声。115K 那次两臂接受度几乎相同
  （2.40 vs 2.46），tok/s 的 +14.7% 才可信。
- 端到端的收益比"每层省下 × 16 层"小：32K 上每层 −91 µs × 16 = −1.46 ms，实测
  −1.0 ms（0.68 倍）；115K 上 −303 µs × 16 = −4.85 ms，实测 −3.6 ms（0.74 倍）。
  verify 内核在一整步里并不独占执行，剩下的被别的 kernel 填掉了。报告一律用实测值。

最终那条"warps 跟网格走"的规则上线后，又冷启动确认了一次
（`& .\_dev\probe\_ab_spec_attn_170hx.ps1 -Smoke`）：日志打出
`reqs=8 block_m=64 warps=4 tile=64`（批量步 → 4 warps），C1 的 32K/115K step 是
**25.0 ms / 33.5 ms**，与上表的 tuned 臂一致；跑完 `stop_vllm.ps1` 后 GPU1 归零。

### 3.5 落地与回退

```powershell
# 装（幂等；会留 .py.orig）
.venv\Scripts\python.exe _dev\patches\apply_spec_attn_170hx.py .venv\Lib\site-packages\vllm
# 只看状态
.venv\Scripts\python.exe _dev\patches\apply_spec_attn_170hx.py --check .venv\Lib\site-packages\vllm
# 回退
.venv\Scripts\python.exe _dev\patches\apply_spec_attn_170hx.py --revert .venv\Lib\site-packages\vllm
```

想临时改回去：`$env:VLLM_SPEC_ATTN_TILE='32'`（或 `VLLM_SPEC_ATTN_WARPS='4'`），重启即可。
`VLLM_SPEC_ATTN_DEBUG=1` 会在日志里打 `[spec-attn] ...`，用来确认内核真的在跑、跑的是什么形状。

**改内核之后必须跑一次** `.venv\Scripts\python.exe _dev\patches\regen_spec_attn_patch.py`，
否则补丁文件里的 blob 号与安装后的文件不一致，启动时 `port_wsl_patches.py --site` 会判
`conflict` 并用旧内核盖掉新的。

## 4. Flash-Next：为什么不适用，真瓶颈在哪

Flash-Next（`qwen4_exp`）的 48 层是 36 层 GDN 线性注意力 + 12 层 `qwen_sparse_attention`。
后者由 `vllm/models/qwen4_exp/nvidia/qsa.py` 接管：它继承 `FlashAttentionBackend` 只是
为了复用元数据构造，实际计算走 QSA 自己的 Triton 内核，**FA2 不读那块 KV 缓存**
（源码注释："QSA dequantizes the fp8 KV in its own Triton kernel and never runs FA2 over
this cache"）。所以 `spec-decode-attn` 这一整类（FA2 在多 query 时只起
`num_reqs × Hkv` 个 CTA）对 Flash-Next 不成立，装上去也不会被调用。

更要注意：`.flashnext-root\.venv` 里**连内核都没有** —— `envs.py` 有那几个声明
（`VLLM_SPEC_DECODE_ATTN`、`VLLM_PREFILL_ATTN` 等，是当年手工插入留下的），但
`flash_attn.py` 没有接线、`ops/spec_decode_attn.py` 也不存在，`VLLM_MARLIN_REPACK_STAGED`
之类没有任何读者。这几个 env 是死配置，别以为翻开关就生效。

它的真瓶颈是**接受长度**：生产配置（MTP-3 + adaptive_k）c1 步时 23.1 ms、接受
1.49 token/步；代码负载 134.7 tok/s、中文散文 105.9 tok/s
（`_dev/docs/FLASHNEXT_SINGLE_CARD_ACCEL_2026-10-21.md` §2.5）。想提速要么抬接受率、
要么降步时；HQ170 能帮的是前者（§5.1 lookup 起草），不是内核形状。

## 5. 需要立项的三条

### 5.1 `dflash2-lookup-drafting` —— 两个模型都吃，收益最大

n-gram 在**请求自己的历史里**找"刚才这段之前的续写"，命中就用点质量分布把草稿填满，
于是 verify 块能超过 drafter 产出的 7 个草稿。HQ170 的数字：复述 25k 文档时
7.83 → 15.0 token/步、260 → 381 tok/s（+47%），且**无损**（点质量 → 拒绝采样仍然精确）。

对我们的意义：agent 场景的"改文件 / 重写一段"就是大段复述，27B 现在 5.3 接受/步、
Flash-Next 1.49 —— 这条对两者都是"抬接受率"，而不是"降步时"。

工程量：HQ170 的补丁 54 KB、8 个文件，其中新增
`v1/worker/gpu/spec_decode/dflash2/lookup.py`（330 行）+ `dflash2/speculator.py` 301 行。
两套树的目录结构都能对上，但补丁是打 0.32.0 的，要按 0.29.1 重切；
`qwen3_dflash.py` 那一半我们的源码树已经碰过（`fix_dflash2_dense_kv.py` 就从这里拿的
`_dense_kv_rows`）。

### 5.2 int8 KV 上的 verify（`spec-decode-int8-kv`）

长上下文下 KV 是随上下文线性增长的唯一项：16 个全注意力层每 token 65,536 B，
229K 上下文就是 15.0 GB/步。`SPEED_27B_170HX_2026-10-29.md` 那次 py-spy 已经把一步的
字节数算清楚了：15.55 GB 权重 + 15.0 GB KV = 30.0 GB/步，41.7 ms 对应 735 GB/s
—— **KV 正好占一半**。

但今天走不通，障碍不在内核：

```python
# .venv/.../v1/attention/backends/flash_attn.py
supported_kv_cache_dtypes = ["auto", "float16", "bfloat16", "fp8", "fp8_e4m3"]
```

`int8_per_token_head` 不在里面 —— FLASH_ATTN 后端根本不接受这个 dtype，而 fp8 的门在
sm80 上不开。HQ170 那边能跑是因为有一整套（`spec-decode-int8-kv` +
`int4-kv-per-token-head` + `pthfa` 后端 + KV writer）。要立项的话是"换 TRITON_ATTN/
int8 KV + 重写 verify 内核"的量级：**不是合并，是重做**。

### 5.3 `marlin-tune-table` / `pthfa`

- `marlin-tune-table` 只是接线，真正要用得在本机编一个可调 Marlin 扩展。decode 是权重
  带宽主导（15.55 GB/步），而实测步速 735 GB/s ≈ 额定 1.49 TB/s 的 49% —— 这里的空间
  只能靠 profiling 定位，不是抄别人的表就能填。
- `pthfa` 是独立 CUDA 扩展（sm_80/86/89 + int8 KV），要 nvcc + MSVC 在本机编，
  且同样卡在"我们的主 KV 不是 int8"上。

## 6. 已确认不适用（附证据）

### 6.1 `gdn-ba-pad-small-m`：本卡没有 cuBLAS 小 M 悬崖

HQ170 在 3090 上测到 `[M,5120]×[5120,96]` bf16 在 M=2..4 是 23.8 µs、M≥5 是 4.9 µs，
于是把 M=2..4 的 batch pad 到 5 行，换来 48 层共 −1.8 ms/步（−4.8%）。

本机（GA100，CUDA graph 内 48 次调用回放，`_dev/probe/_gdn_ba_small_m.py`）：

| K × N | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5120 × 96 | 6.8 | 8.1 | 6.9 | 6.8 | 7.2 | 7.2 | 6.9 | 6.6 |
| 2560 × 96 | 3.7 | 7.1 | 7.2 | 7.2 | 7.2 | 7.2 | 7.2 | 7.2 |

M=2..4 与 M≥5 同一档（差 ≤1.3 µs），**没有悬崖** —— 这块卡的 cuBLAS 没挑那个内核。
移植过来大约是零收益；写在这里以免有人再试一遍。

（顺带：不套 CUDA graph 时同一形状每次都是 ~22 µs，因为 Windows 每次 launch 的开销
把 5–7 µs 的 GEMM 淹掉了 —— 和 `_dev/docs/` 里"用 CUDA graph 量内核"的既有结论一致。）

### 6.2 MIN_BATCH 门控：不要合

HQ170 给 split-KV 加了"只在 `num_reqs >= 4` 时走"，但他们自己在 `170hx.env.example`
里把它设成 `0`（关掉）：C1 长上下文会退回 FA2、丢掉 tile=64 的收益，而 256/256 短协议
两条路径持平。我们的 27B 默认就是长上下文单流，所以**保持不门控**。

### 6.3 自适应 NSEG：不做默认

他们的 `_segments()` 在 C8 算出 2 段，实测 73.2 ms vs 固定 16 的 70.0 ms（慢 4.6%）。
我们的形状 C1 是 `1×4×16 = 64` 个 CTA（74 SM）、C8 是 512 个，本来就不缺铺满；
默认仍是 16，只留 `VLLM_SPEC_ATTN_NSEG` 供 A/B。

### 6.4 其余

`VLLM_MARLIN_REPACK_STAGED=1`（已有，当初实测零收益）、`expandable_segments:False`
（两个启动器都已设）、`--mamba-ssm-cache-dtype float16`（已有）、embed/lm_head 再量化
（checkpoint 已是 int4/int8）、草稿词表（已有 `mtp_draft_vocab_ids.pt`）、
`prefill-attn-int8`（已有，本机 −3.6%~+1.1%）、`sampler-small-topk-fast-softmax`（已有）、
`vision-tower-cpu-offload`（32 GB 卡的手段）、`hybrid-sw-block-promote`（27B 无滑动窗口层）。

## 7. 复现

```powershell
# 形状矩阵 / 落地形状 / 正确性（GPU2 上跑，不碰服务）
$env:CUDA_VISIBLE_DEVICES='2'
.venv\Scripts\python.exe _dev\probe\_spec_attn_170hx_batch_matrix.py
.venv\Scripts\python.exe _dev\probe\_spec_attn_170hx_shipped.py
.venv\Scripts\python.exe _dev\probe\_spec_attn_170hx_check.py

# GDN ba 形状（本卡是否复现 cuBLAS 悬崖）
.venv\Scripts\python.exe _dev\probe\_gdn_ba_small_m.py

# 端到端 A/B（两臂各自冷启动，约 12 分钟）
& .\_dev\probe\_ab_spec_attn_170hx.ps1 -Gpu 1 -Port 8000
Get-Content _dev\out\specattn_ab\ab.txt
```

## 8. 附：这次新增/改动的文件

| 文件 | 作用 |
| --- | --- |
| `_dev/patches/spec_attn_170hx/spec_decode_attn.py` | 调优后的内核（唯一真源） |
| `_dev/patches/apply_spec_attn_170hx.py` | 安装 / `--check` / `--revert` |
| `_dev/patches/regen_spec_attn_patch.py` | 改完内核后重写补丁文件里那一节（blob + 行数 + 正文） |
| `_dev/patches/wsl/spec-decode-attn.patch` | 该文件那一节已按新内核重新生成 |
| `_dev/probe/_spec_attn_170hx_batch_matrix.py` | tile × warps × 批大小 2×2 矩阵 |
| `_dev/probe/_spec_attn_170hx_sweep.py` | 旧/新形状的上下文扫描（4K–128K，C1/C4） |
| `_dev/probe/_spec_attn_170hx_shipped.py` | 落地规则实际选出的形状与收益 |
| `_dev/probe/_spec_attn_170hx_check.py` | fp32 参考实现的正确性比对 |
| `_dev/probe/_gdn_ba_small_m.py` | GDN `in_proj_ba` 的 M=1..8 形状表 |
| `_dev/probe/_ab_spec_attn_170hx.ps1` | 端到端 A/B 驱动 |
| `_dev/probe/_mk_long_prompt.py` | 32K / 120K 的确定性长 prompt |
