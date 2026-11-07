# 上游同步调研：从 fork 到现在（2026-11-07）

回答一个问题：**`hongguifeng/vllm-windows` 从 fork 到现在，上游有哪些更新值得合并进
`flash-next-win`。**

扫描时间 2026-11-07 00:25（Asia/Shanghai）。所有数字都可以用 §10 的命令复现。

## 0. 结论

1. **有两条上游通道，不是一条。** 我们的分支是从 `origin/main`（2026-09-18）拉出来的，
   这条线只同步到 **2026-10-10**（PR #60973）；而 fork 的父仓库默认分支
   `origin/vllm-for-windows` 已经到 **v0.33.0 / 2026-11-06**，上游内容到 **2026-10-31**
   （PR #64802）。**后者是前者的超集**，多出 1042 个 commit。
2. **整包 merge 不可行，别试。** `git merge-tree` 实测：合 `origin/main` 有 **38 个冲突
   文件**，合 `origin/vllm-for-windows` 有 **82 个**（其中 37 个两条线都冲突，还包含 4 个
   「上游删除 / 我们修改」）。原因是我们在 675 个文件上有 135 个 commit 的自有改动。
3. **真正值得拿的不多。** 2256 个上游 commit 里，903 个带 ROCm/XPU/TPU/CPU/CI/docs 标签，
   其中 399 个除了这些标签没有别的主题 —— 直接跳过。按我们的栈（Windows + sm_80 CMP
   170HX + qwen4_exp/Qwen3.8 + MTP/DFlash + W4A16/EXL3 + host KV tier）过滤后，**T0 只有
   7 条，T1 大约 25 条**。
4. **最高价值的一块不在上游 vLLM，而在 SystemPanic 的 Windows 层。** v0.33.0 那个 release
   commit 动 85 个文件，其中 **42 个和我们补过的文件重叠**；`vllm/v1/kv_offload/cpu/
   shared_offload_region.py` 上游用 `CreateFileMapping` 命名 section 重写了，我们用的是
   temp 目录里的 `.mmap` 文件 —— 这正是当前 host KV tier 故障调查的中心文件。
5. **架构上要提前决定的事**：上游在把 KV cache 规划拆出 `kv_cache_planning.py`、把
   KV connector 统一成 UMBP（代码只落到 3/10）、把 qwen4_exp 的 `config.py` 删掉重排。这些
   会和我们改得最重的几个文件正面撞，越晚跟越贵。

## 1. fork 拓扑

| | |
| --- | --- |
| 当前项目 | `hongguifeng/vllm-windows`（GitHub 上 2026-10-01 建 fork） |
| fork 父仓库 | `SystemPanic/vllm-windows`（默认分支 `vllm-for-windows`，`main` 是上游同步线） |
| 源头 | `vllm-project/vllm` |
| git 上的 fork 点 | `3ce95f3619` = 2026-09-18，`main` 最后一次同步上游（`Merge branch 'vllm-project:main'`） |
| 本地分支 | `flash-next-win`，领先 `fork/flash-next-win` **17 个未推** commit |
| 我们的改动 | 相对 fork 点 **135 commit / 675 文件**（其中 Python+csrc 约 175 个源文件） |

注意：GitHub 上的 fork 创建日（10-01）和 git 分叉点（09-18）不是一回事。我们的 `main`
在 10-01 之前就已经停在 09-18 的上游快照上，所以「从 fork 到现在」在 git 里就是
**09-18 → 今天**这个窗口。

## 2. 两条上游通道

| | `origin/main` | `origin/vllm-for-windows`（fork 父仓库默认分支） |
| --- | --- | --- |
| 顶端 | `3073bab64f` 2026-10-29「Update README.md」 | `81bde37ea6` 2026-11-06「Simplified RTX Spark instructions」 |
| 最后一次上游同步 | `ebe73f1474` 2026-10-10（到 PR #60973） | 内容上到 2026-10-31（PR #64802） |
| 相对我们 HEAD 的差距 | 1216 个非 merge commit | **2256 个**非 merge commit |
| 内容 | 纯上游 vLLM | 上游 vLLM + SystemPanic 的 Windows 补丁 |
| 近期 release | 无 | v0.31.0（10-13）、v0.32.0（10-22）、v0.33.0（11-04） |

`origin/main..origin/vllm-for-windows` = 1042 个 commit，其中按作者统计基本全是上游
vLLM 贡献者（Javier 只占 3 条：两条 README + `vLLM for Windows v0.33.0 release`）。
抽样验证 7 个我们 gap 里的 commit，**全部是 `vllm-for-windows` 的祖先** —— 所以它确实
是超集。

⚠️ 浅克隆假象：本仓库 `.git/shallow` 里有 `84030bbe3d`（2026-09-11），
`vllm-for-windows` 这条线到那里就断了。所以 `git rev-list --count origin/vllm-for-windows..
origin/main` 报 20326 并不代表真的分叉，只是 vllm 主线的老历史没被这条线带上。

## 3. 合并成本实测

用 `git merge-tree`（不落盘、不改工作区）算真实冲突面：

| 目标 | 冲突文件数 | 说明 |
| --- | --- | --- |
| `origin/main` | **38** | 纯 content 冲突，2 个 modify/delete |
| `origin/vllm-for-windows` | **82** | 含 4 个 modify/delete、qwen4_exp 目录重排 |
| 两者的交集 | 37 | 这些是真正的硬骨头 |

`origin/main` 那 38 个冲突里，上游在 gap 期间改得最狠的几个：

| 文件 | 上游 commit 数 | 备注 |
| --- | --- | --- |
| `vllm/v1/worker/gpu/model_runner.py` | 39 | MRV2 主力，我们改了 224 行 |
| `vllm/v1/core/sched/scheduler.py` | 26 | |
| `vllm/v1/worker/gpu_worker.py` | 24 | |
| `vllm/engine/arg_utils.py` | 18 | |
| `vllm/v1/core/single_type_kv_cache_manager.py` | 16 | |
| `vllm/v1/attention/backends/flashinfer.py` | 9 | |

反直觉的一点：上游改得**最多**的两个文件反而不冲突 —— `vllm/config/vllm.py`（40 次）和
`vllm/envs.py`（19 次）都能自动合并（两边改在不相邻的区域）。所以「上游改得多」不等于
「难合」，真正的成本集中在 KV/调度/runner 这几个文件上。

还有一处方向性问题：`csrc/libtorch_stable/quantization/gptq_allspark/allspark_qgemm_w8a16.cu`
是「**上游删除 / 我们修改**」——上游已经退役 allspark w8a16，我们还在维护它。合上游就意味着
决定这条路径留不留。

我们改过、上游也改过的文件共 **97 个**（`_dev/_scratch/overlap_files.txt`）。这 97 个
决定了下限：任何形式的整包 merge 都要人工过 38–82 个冲突。

**结论：走 cherry-pick（重切补丁），不 merge。** 这也和本仓库既有的 `_dev/patches`
做法一致。

`origin/vllm-for-windows` 不能 merge 的额外原因：它的 lineage 是「每次 rebase 到新上游 +
一个压平的 release commit」，和我们的 `main` 血统不共享 merge-base 附近的历史。它还会
多删掉两个我们改过的文件：`csrc/libtorch_stable/mamba/static_switch.h` 和
`csrc/libtorch_stable/moe/marlin_moe_wna16/generate_kernels.py`（这两处删除只发生在
`vllm-for-windows` 上，`origin/main` 没有）。

## 4. T0 —— 直接命中我们的硬件的 7 条

「CLEAN」= 当前工作区 `git show <sha> | git apply --check` 通过；「重切」= 需要手工对
（大多是 1–20 行的偏差）。

注意日期：**10-10 之后的 commit 只存在于 `origin/vllm-for-windows`**（`origin/main` 的
同步停在 #60973），所以下表中 10-13 之后的几条只能在 `vllm-for-windows` 那条线上找到。
不过本地对象库已经 fetch 全了，直接按 hash cherry-pick 就行。

| # | commit | 日期 | 内容 | 应用 | 为什么值得 |
| --- | --- | --- | --- | --- | --- |
| 1 | `bc3ddb198a` | 10-13 | `[Model][Qwen4Exp] FP8 QSA main KV cache on Ampere (sm_80, sm_86)` #60602 | 重切（`qsa.py` / `ops/qsa.py`，我们没改过这两个文件） | 我们的基线只有 #55557（fp8 QSA KV），Ampere 分支缺。这条补上 sm_80 的 e4m3 byte-decode（Triton 无 fp8 指针类型时按位解）+ 针对 A100 的 128-wide tile。**这是我们能把 QSA 主 KV 压到 fp8 的开关**，对 262K 上下文的 KV 池是直接的容量收益 |
| 2 | `a2be4d3cc7` | 09-28 | `[Bugfix][Qwen4Exp] Release the profiling KV cache held by QSA key views` #58961 | **CLEAN** | QSA key view 把 profiling 阶段的 KV 缓存钉住不放，直接吃显存 |
| 3 | `4f52fa35ef` | 10-05 | `[Bugfix] Fix Qwen4Exp PLE embedding rejecting INC (AutoRound) checkpoints` #59990 | 重切（`common/ngram_embedding.py`，我们改的是 `nvidia/` 下的同名文件） | 我们跑 AutoRound W4A16，PLE 是 qwen4_exp 的关键路径；这条让 PLE embedding 在 INC/AutoRound 权重且 `.*ple.*` 被排除量化时正确走未量化分支，否则 `NotImplementedError` |
| 4 | `ac28877f0e` | 10-12 | `[Bugfix] Fix out-of-bounds lookahead in adaptive block verification` #60945 | **CLEAN** | 我们自己的 `vllm/v1/spec_decode/dynamic/adaptive_k.py` 是同一块功能；这条修越界 lookahead |
| 5 | `6491f481a7` | 09-25 | `[Bugfix] Stop allocator fragmentation from shrinking the KV cache during memory profiling` #58430 | 重切（`gpu_worker.py`，我们改了 79 行） | 分配器碎片让 profiling 报出来的可用显存偏小 → KV 池被平白砍掉。和我们 `_scoped_allocator_max_split` 是同一个问题域，**直接加 KV 池容量** |
| 6 | `d5051abaf1` | 09-25 | `[Bugfix][Mamba] Restore prompt-tail prefix-cache hits with MTP` #58368 | 重切（`single_type_kv_cache_manager.py`，**2 行**） | 我们为了 prompt-tail 命中做了本地 workaround（`drop_eagle_checkpoint_block`）。这条是上游同问题的正式修法，先对齐再决定能不能撤掉本地 hack |
| 7 | `6fa67afed9` | 10-06 | `[Bugfix][Core] Retire stale Mamba spec blocks in prefill checkpoint steps` #59759 | **CLEAN** | MTP + prefill checkpoint 下 mamba spec block 不回收；同一文件、同一问题域 |

另有 3 条也是一行级、可以顺手带：

- `79468c20ef` `[Bugfix][GDN] Fix stateless first-chunk classification` #51565（**CLEAN**）
- `e161a0798c` `[Perf][Core] Reduce free KV cache queue overhead` #60269（**CLEAN**）
- `19b0efce30` `[Perf][Core] Skip the null head of sliding-window block tables` #61724（重切，6 个文件）

## 5. T1 —— 按主题分组，值得排期

### 5.1 KV offload / host tier（52 条，我们当前主线）

这一块上游 10 月修得非常密，而且**改的就是我们正在改的文件**
（`kv_transfer/.../offloading/{events,scheduler}.py`、`v1/kv_offload/cpu/*`、
`v1/simple_kv_offload/manager.py`）。按语义分四组，建议按组重切：

| 组 | commits | 内容 |
| --- | --- | --- |
| 事件元数据 | `70fc359d25`(#57453)、`6af9fc27fc`(#59855)、`550c1cbb8b`(#59703) | 批量转换/占位事件里丢 offload 元数据和 group 分类 |
| 恢复与重启 | `921ed7fa11`(#60810)、`a64fc94081`(#60574)、`6f51433838`(#63010, **CLEAN**)、`14aefcd4f9`(#62929) | resume 后 block table 没重置、同 step 新 load 被覆盖、cursor 不复位、cache reset 后 promotion 被提前放行 |
| 供给与背压 | `2b1f75c80f`(#61780)、`02653fa22c`(#59140)、`e113018f50`(#61050)、`1d3f05aadb`(#63652) | 二层 store 失败当背压、按比例丢弃算错、LRU 批量 store 丢运行中前缀、把滑窗块当有效块存 |
| pin / 共享内存 | `2bea22002d`(#58497, **CLEAN**)、`5341b5ba7d`(#59544)、`483e0c24c7`(#59545)、`21f4b6dc84`(#59546) | 用 worker rank 选共享槽位（**多 worker / TP≥2 时必踩**）、只 pin 自己的槽位、pre-fault 分给多 worker、把 region 拆成多个 shm 文件 |

另有 4 条只动 `tiering/` 的新文件、**CLEAN**：`1757f6720c`(#61390)、`503e4e16ad`(#63126)、
`8c6e770a1c`(#63655)、`18f8f96025`(#59862)。

### 5.2 hybrid Mamba / GDN 前缀缓存（78 条）

按依赖顺序上，它们是同一个 bug 家族的不同切面：

`d5051abaf1`(#58368) → `6fa67afed9`(#59759) → `7e583e615c`(#59175, align 模式下的
block 预留与 prompt-end 驱逐) → `d8fa463e2b`(#60533, hybrid 边界不一致，最大的一条) →
`3d6853b32c`(#55601) → `0bce411a07`(#55390, MTP draft group 定位标注) →
`0bfeb8d0e3`(#54163, DFlash/DSpark 不再丢最后一个前缀块) → `2fb320d830`(#61589,
EAGLE 前缀缓存的 lookahead block hash)

性能侧：

- `87a4bf664f`(#58763) GDN 纯 spec-decode 行切片，替掉 host-mask gather
- `dd3bc9c72f`(#58762) 跨 KV cache group 复用 Mamba/GDN metadata
- `c825e1d235`(#58737) mamba align block-table gather 合成 1 个 Triton kernel，**7→1，该 kernel 6x**
- `10cc2f6ae2`(#55504) 给 GDN spec decode 的 query 宽度加上界
- `3dc6def360`(#53036) adaptive verification 的 varlen Mamba2 decode

### 5.3 Spec decode / DFlash / MTP（172 条，我们只挑得到 10 条左右）

- `74c5cbcd7b`(#57053) **autoregressive speculator 尊重 dynamic K，kernel 1.2–1.3x** —— 我们自带 adaptive K，这条是配套
- `fbe133ff30`(#61509) adaptive verification 的 profiling cache 不该算进 CUDA graph 显存
- `4135590ffe`(#63431) 同上，跳过 CUDA graph 显存 profiling 里的自适应验证成本测量
- `388a610dfb`(#59511) / `04730e8270`(#57632) DFlash 的 context combine / K-V 预计算挪进 draft CUDA graph
- `856b98415b`(#62784) 没有请求能用上 draft 的 step 直接不 drafting
- `37cf712552`(#63251) drafter 不能越出自己的 rotary cache
- `c4d424c2e2`(#56448) DFlash/DSpark profiling query batch 加上界
- `d2983f2f16`(#56734) dummy draft step 别通过过期 block-table 行写 KV

### 5.4 其余值得看的单点

- `554340f3d3`(#46963) **NVFP4 KV cache 在 SM8x/SM12x + FlashInfer**（CLEAN）。这台机器
  `.venv` 里确实装了 flashinfer 0.6.11.post3，但 `requirements/cuda.txt` 写着
  `sys_platform != "win32"` —— 先确认 Windows 上 FlashInfer 真能跑，再决定要不要
- `183625d4f9`(#60219) `--moe-backend marlin` 遇到未量化 MoE 层回退到 auto
- `9b29370524`(#58950) 8-bit 非对称 GPTQ MoE 的 w13 zero-point 分片
- `e5fce7b56b`(#57421) Marlin/Humming 共享 persistent workspace

## 6. Windows 层：SystemPanic v0.32/v0.33 与我们重叠的 42 个文件

这是本次调研里**投入产出比最高**的一块，但也是最容易被忽略的，因为它不是「上游 vLLM」，
而是 fork 父仓库自己维护的 Windows 补丁。

事实：

- v0.32.0（10-22）和 v0.33.0（11-04）各自是一个**压平的 release commit**
  （parents 分别是 `f7b9207924` / `4ba787ec99`），**互为兄弟而不是父子** —— 它们各自
  rebase 到当时的上游。所以只能按文件比，不能按 commit 顺序走。
- v0.33.0 那个 commit 动 **85 个文件**，其中 **42 个是我们也改过的**
  （`_dev/_scratch/v033_files.txt` 是全表）。
- 我们仓库根的两个 Windows 构建脚本确实是从这条线拿的，而且**基本已经对齐**：
  `fix_cuda_13_align.py` 与上游只差文件末尾换行；`fix_cutlass_msvc.py` 上游多出的唯一实质改动是
  arm64 的 `tensor_fill.h`（`Element(NAN)` → `std::numeric_limits<float>::quiet_NaN()`），
  **对 x86 无影响**。`requirements/windows.txt` 只差一行：`triton-windows==3.6.0.post26`（我们）
  vs `3.8.0.post29`（上游）—— 这是我们有意钉的版本，需要单独确认，不是 bug。

最需要看的一个文件：**`vllm/v1/kv_offload/cpu/shared_offload_region.py`**

| | 我们的实现 | 上游 v0.32.0 / v0.33.0 |
| --- | --- | --- |
| 共享内存 | temp 目录下的 `vllm_offload_<engine_id>.mmap` 文件，映射后靠句柄 | `_winapi.CreateFileMapping(INVALID_HANDLE_VALUE, …)` 建 **pagefile-backed 命名 section**，`mmap(-1, size, tagname=name)` 打开 |
| 生命周期 | 「Windows 不肯删映射中的文件」，只能映射关掉后再删，另加 `_sweep_stale_regions()` 扫残留 | 内核在最后一个句柄/视图关闭时释放，**没有 unlink 这回事** |
| 创建者选举 | 对 temp 文件 `O_CREAT\|O_EXCL`，赢的那个 `ftruncate`，其余轮询等文件长大 | `ERROR_ALREADY_EXISTS` 当 `O_EXCL` 用 |
| 空间不足 | 无专门处理 | 捕获 Win32 **1455**（commit limit）并给出「减小 CPU offloading 或加大 page file」的明确报错 |
| 预填充 | 无 madvise 时逐页 touch | `MADV_POPULATE_WRITE`，并按 `_MIN_SEGMENT_BYTES = 1 GiB` 分片绕过 per-file 串行化 |

我们的本地注释写着「Windows 既没有 POSIX 共享内存也没有 MADV_*」，而上游证明了**有等价的
`CreateFileMapping` 路径**。再叠加一条已有的观察：`_dev/docs/FORK_CMP170HX_SURVEY_V2_2026-10-22.md`
里记着「全开会吃掉 114 GiB/进程并以**错误 1455** 杀掉 TP worker」—— 上游那段代码正是为这个
错误写的。**建议先读这一份实现，再决定要不要把我们的 file-based 方案换掉**（这一步不需要
动任何别的上游代码，风险可控，而且直接落在当前 KV tier 的故障调查上）。

其余 10 月 Windows 侧改动较大、和我们的痛点重合的文件（v0.32.0 → v0.33.0 的规模）：

`vllm/distributed/device_communicators/shm_broadcast.py` +87、`parallel_state.py` +83、
`v1/executor/multiproc_executor.py` +170、`v1/engine/utils.py` +176、`vllm/v1/worker/gpu_worker.py`
+98、`vllm/utils/system_utils.py` +114、`vllm/compilation/compiler_interface.py` +111、
`vllm/envs.py` ±155。这些是 Windows 多进程 / 共享内存 / 编译缓存，正好是我们打补丁最密的地方
（注意：这个 stat 里混了同期上游 vLLM 的改动，不是纯 Windows 增量）。

## 7. 明确不要引入

| 类别 | 依据 | 量级 |
| --- | --- | --- |
| ROCm / XPU / TPU / CPU / ARM64 / RTX Spark / Rust frontend / NIXL / Mooncake / P2P / OBJ / KVCR / CI | 我们的硬件是 2× sm_80 + Windows | 903 条带这类标签，其中 **399 条除此外无其他主题 → 直接跳过** |
| HiSparse（27 条） | 依赖 host pool + trtllm-gen，且重写了 `block_pool.py` / `single_type_kv_cache_manager.py`；与我们的改动正面冲突，sm_80 上没看到收益证据 | 27 |
| SM90/SM100 专属 | `XQA on SM12x`、`UltraQuant 4-bit KV`、`fp8_ds_mla on SM90`、`Humming on SM90`、`CUTLASS W4A8` 等 | 约 20 |
| 模型专属 | GLM-5.3-Flash / Kimi-K3 / DeepSeek-V4 / MiniMax-M3 / Nemotron / Granite | 约 120 |
| 纯文档 / 测试重排 / ruff / CODEOWNERS | — | 约 40 |

## 8. 架构变动预警（不是「合并」，是「要不要跟」）

上游在 10 月做了几个会让我们越来越难跟的重构，**建议现在就定调**：

| 重构 | commit | 影响 |
| --- | --- | --- |
| **UMBP** 统一 KV connector | `a97d19d792`(#61789, 10-15)、`82b7dad5e3`(#61790, 10-20)、`c0f9fff649`(#61791, 10-24)，测试 `51d43b3683`(#61792, 10-26) | 新增 `kv_transfer/kv_connector/v1/umbp/` 约 1800 行：`KVLayoutPlanner` / `KVRange` / `KVRegion` / `BlockIdentityCodec` / `RankTopology` + `UMBPStoreConnector`。代码只到 3/10，5–10 未落。**这看起来就是上游版的「我们正在手写的那层 KV tier」** —— 值得先读，决定我们的 tier 是挂在它上面还是继续独立 |
| KV 规划拆文件 | `df6c7ad031`(#61183, 10-13)、`b544587408`(#53558) | `kv_cache_utils.py` 里的规划逻辑搬到新的 `v1/core/kv_cache_planning.py`，并引入可插拔的 `KVCacheConfigBuilder`。我们改得最重的几个文件之一 |
| 可插拔 KV cache dtype | `9499c949be`(#52670, 10-20) | KV cache 数据类型变成插件，和我们的 fp8/nvfp4 试验相关 |
| qwen4_exp 重排 | 10 月（**在 `origin/main` 的 gap 里就已经发生**） | 上游删掉 `vllm/models/qwen4_exp/config.py`（合 `origin/main` 时就报 modify/delete），新增 `common/ops/ple.py`、`common/ngram_embedding.py`、`nvidia/ops/cute_dsl/`。我们在 `nvidia/{model,mtp,ple_layer,ngram_embedding}.py`、`nvidia/ple_ssd*.py`、`exl3_ple.py`、`nvidia/qsa.py` 上的定制要跟着挪 |

## 9. 建议的执行顺序

1. **先做 Windows 层对照**（§6）：只读 v0.33.0 的 `shared_offload_region.py`，决定是否替换。
   不牵动上游代码，收益直接落在当前故障上。
2. **T0 里两条 CLEAN 的直接上**：`a2be4d3cc7`、`6fa67afed9`（外加 §4 末的
   `79468c20ef`、`e161a0798c`）。
3. **T0 里 5 条重切**：`bc3ddb198a`（最值钱）、`4f52fa35ef`、`6491f481a7`、
   `d5051abaf1`、`ac28877f0e`。
4. **KV offload 四组按组重切**（§5.1），顺序：事件元数据 → 恢复与重启 → 供给与背压 → pin/共享内存。
   其中 `2bea22002d` 是 CLEAN 且 TP≥2 时必踩，可以提前。
5. **hybrid Mamba 链**（§5.2）按给定顺序一条一条上，它是同一 bug 家族的连环修，跳着来会互相打架。
6. **spec decode / GDN 性能**（§5.2 后半 + §5.3）视性能目标排期。
7. 先 **不要**碰 UMBP / KV 规划拆分（§8），等它们落地到 5/10 以上再评估。

工作区现在有未提交的 KV tier 改动，cherry-pick 请在 scratch 分支或 worktree 里做：

```powershell
git worktree add ..\vllm-windows-upstream -b upstream-probe flash-next-win
cd ..\vllm-windows-upstream
# 单条：能 apply 就直接落地
git show <sha> | git apply --3way
# 或者
git cherry-pick -n <sha>
```

## 10. 复现方法

```powershell
git fetch --all --prune

# 拓扑
git merge-base flash-next-win origin/main            # 3ce95f3619（09-18）
git rev-list --count --no-merges flash-next-win..origin/main               # 1216
git rev-list --count --no-merges flash-next-win..origin/vllm-for-windows   # 2256

# 冲突面（不落盘）
git merge-tree --write-tree --name-only flash-next-win origin/main

# 单条是否还贴得上
git show <sha> | git apply --check --whitespace=nowarn

# 主题分桶（本次用的筛选）
git log --no-merges --format='%h|%ad|%an|%s' --date=short flash-next-win..origin/vllm-for-windows
```

底稿（`_dev/_scratch/`，未提交）：

- `upstream_gap.txt` — `origin/main` 侧 1216 条
- `vfw_gap.txt` / `vfw_bucketed.txt` — `vllm-for-windows` 侧 2256 条 + 主题标签
- `overlap_files.txt` — 上游改过且我们也改过的 97 个文件
- `overlap_hotspots.txt` — 这 97 个文件各自被上游改了多少次
- `conflicts_main.txt` / `conflicts_vfw.txt` — 38 / 82 个冲突文件
- `v033_files.txt` — v0.33.0 release commit 动的 85 个文件

局限：`git apply --check` 只是「此刻能否贴上」的快照，重切成本不等于不可做；
冲突数来自 `merge-tree` 的 3-way 合并，和逐条 cherry-pick 的冲突不是一回事（后者通常更少）。

---

## 附录 A：合并清单（一页表）

「成本」列：**CLEAN** = 当前工作区 `git apply --check` 通过；**小重切** = 1–20 行偏差；
**重切** = 多文件、要逐块核对。收益里标「推断」的是我的判断而非上游实测数字。

### A1. T0：直接命中我们的硬件 / 模型 / 权重格式（10 条）

| # | commit | PR | 内容 | 收益 | 成本 |
| --- | --- | --- | --- | --- | --- |
| 1 | `bc3ddb198a` | #60602 | Qwen4Exp 的 QSA 主 KV 在 sm_80/sm_86 上改成「缓存保持 uint8、kernel 按位解码」，并加 A100 专用 128-wide tile | **性能**（不是可用性）：实测基线在 sm_80 上 fp8 路径**本来就是通的**，所以这条不是开关；上游给的理由是 fused writer 在 sm_89 以下收不了 fp8 指针，另外 A100 上宽 tile 更快。对我们还多一层价值：以后要拿 fused QSA prepare 时不会卡在 sm_80 | **已落地**（只取两个自洽 hunk，第三个依赖我们还没有的 fused prepare） |
| 2 | `a2be4d3cc7` | #58961 | QSA key view 持有的 profiling KV 缓存及时释放 | **容量**：启动/profiling 不再白占一份 KV | CLEAN |
| 3 | `4f52fa35ef` | #59990 | PLE embedding 识别 INC/AutoRound 的 `extra_config` 排除项 | 我们要的效果**已经在树上**（`nvidia/ngram_embedding.py` 里 `isinstance(quant_config, INCConfig)` 直接走未量化，来自 254c2ff5db）。上游那版多一步 `config_parser.resolve(...).quantized`，只在 INC 明确量化 PLE 时才不同 | 无需动作 |
| 4 | `ac28877f0e` | #60945 | adaptive block verification 的 lookahead 越界读修复 | **正确性**：我们自写的 `adaptive_k.py` 走同一条路 | CLEAN |
| 5 | `6491f481a7` | #58430 | profiling 期间用 `max_split_size` 抑制分配器碎片 | 代码**已在树上**（`_scoped_allocator_max_split`，20 MiB，两个 profiling 点都用了）；这条只带来上游的回归测试，18 项全过 | 已落地（只取了测试） |
| 6 | `d5051abaf1` | #58368 | MTP 下恢复 prompt-tail 前缀缓存命中（`use_eagle` → `drop_eagle_checkpoint_block`） | **已经在树上**：我们的 `f1ad606eb9`（10-05）改了同一行、内容一致，cherry-pick 是空补丁。上游多一个回归测试 `test_mamba_prefix_cache_drops_hash_block`，值得单独补 | 无需动作（测试可选） |
| 7 | `6fa67afed9` | #59759 | prefill checkpoint 步骤回收陈旧的 mamba spec block | **正确性 + 容量** | CLEAN |
| 8 | `79468c20ef` | #51565 | GDN stateless first-chunk 归类修正 | **正确性**：GDN prefill 元数据首个 chunk | CLEAN |
| 9 | `e161a0798c` | #60269 | 降低 free KV cache 队列开销 | **CPU**：每步调度线程开销 | CLEAN |
| 10 | `19b0efce30` | #61724 | 跳过 sliding-window block table 的空 head | **CPU/带宽**：每步 block table 拷贝与 kernel 入参 | **留待专门重切**：4 个文件各 1 个冲突 hunk（导入表 + `pop_blocks_for_free`），动的是 KV core，不宜顺手改 |

### A2. T1：KV offload / host tier（我们当前主线，改的就是我们在改的文件）

| 组 | commits | 内容 | 收益 | 成本 |
| --- | --- | --- | --- | --- |
| 事件元数据 | `70fc359d25` #57453、`6af9fc27fc` #59855、`550c1cbb8b` #59703 | 批量转换和占位事件里 offload 元数据 / group 分类被丢掉 | **正确性**：tier 侧的指标与命中判定不再失真 | **三条已处理**：`70fc359d25` 树上已有；另两条已落地 |
| 恢复与重启 | `921ed7fa11` #60810、`a64fc94081` #60574、`6f51433838` #63010（CLEAN）、`14aefcd4f9` #62929 | resume 后 block table 没重置、同 step 的新 load 被覆盖、store cursor 不复位、cache reset 后 promotion 提前放行 | **正确性**：会话续写/重启不串味 —— 我们的 tier 正在做续写 | 三条已落地；#62929 依赖我们不存在的 backpressure 子系统 |
| 供给与背压 | `2b1f75c80f` #61780、`02653fa22c` #59140、`e113018f50` #61050、`1d3f05aadb` #63652 | 二层 store 失败当背压、按比例丢弃算错、LRU 批量 store 丢运行中前缀、把滑窗块当有效块存 | **稳定性**：写盘/写二层失败时不至于雪崩或丢请求前缀 | `e113018f50`、`1d3f05aadb` 已落地；另两条要先补 `23e26e0588`(#50045) 的整个 backpressure 模块 |
| pin / 共享内存 | `2bea22002d` #58497（CLEAN）、`5341b5ba7d` #59544、`483e0c24c7` #59545、`21f4b6dc84` #59546 | 用 worker rank 选共享槽位、只 pin 自己的槽位、pre-fault 分摊到多 worker、region 拆成多个 shm 文件 | **正确性 + 启动时间**：TP≥2 时槽位选错是必踩项；大 region 预填充不再串行 | 两条已落地；#59544 卡在上游 host_register 重构，且我们在 Windows 上默认不 pin；#59546 是 Linux 专属 |
| 单点（全 CLEAN） | `1757f6720c` #61390、`503e4e16ad` #63126、`8c6e770a1c` #63655、`18f8f96025` #59862 | 已发布的 fs block 视为已存、异步 lookup 迭代器异常、对象键按 `blocks_per_chunk` 命名、cache reset 释放 pending pin | **正确性**：边界条件 | 全部 CLEAN |

### A3. T1：hybrid Mamba / GDN 前缀缓存

| 顺序 | commit | 内容 | 收益 | 成本 |
| --- | --- | --- | --- | --- |
| 1 | `6fa67afed9` #59759 | 见 A1-7 | — | CLEAN |
| 2 | `7e583e615c` #59175 | align 模式下 mamba prefill checkpoint 的 block 预留与 prompt-end 驱逐 | **正确性**：prefix cache 边界算错会少命中或多占 | 重切 |
| 3 | `d8fa463e2b` #60533 | hybrid Mamba 前缀缓存边界不一致（这条最大，16 个文件） | **正确性**：hybrid 模型的块边界统一 | 重切（大） |
| 4 | `3d6853b32c` #55601 | 前缀命中时用 `mamba_block_size` 给 hybrid mamba state index 播种 | **正确性** | 小重切 |
| 5 | `0bce411a07` #55390 | hybrid grouping 路径上按位置标注 MTP draft KV group | **正确性**：MTP + hybrid 的 KV 分组 | 小重切 |
| 6 | `0bfeb8d0e3` #54163 | DFlash/DSpark 不再丢掉最后一个前缀块 | **延迟**：前缀命中 + 可能替掉我们的本地 workaround | 小重切 |
| 7 | `2fb320d830` #61589 | EAGLE 前缀缓存的 lookahead block hash（24 个文件） | **延迟**：spec decode 下的前缀命中率 | 重切（大） |

性能侧（可选、独立）：

| commit | 内容 | 收益 |
| --- | --- | --- |
| `87a4bf664f` #58763 | GDN 纯 spec-decode 行切片，替掉 host-mask gather | **延迟**：少一次 host→device mask 构造 |
| `dd3bc9c72f` #58762 | 跨 KV cache group 复用 Mamba/GDN metadata | **CPU**：每步元数据构建 |
| `c825e1d235` #58737 | mamba align block-table gather 合成 1 个 Triton kernel | **上游实测：7 个 kernel 合 1，该 kernel 6x** |
| `10cc2f6ae2` #55504 | GDN spec decode 的 query 宽度加上界 | **正确性/稳定性** |
| `3dc6def360` #53036 | adaptive verification 的 varlen Mamba2 decode | **延迟**：自适应验证路径 |

### A4. T1：spec decode / DFlash / MTP

| commit | 内容 | 收益 | 成本 |
| --- | --- | --- | --- |
| `74c5cbcd7b` #57053 | autoregressive speculator 尊重 dynamic K | **延迟**：上游实测 kernel 1.2–1.3x，我们自带 adaptive K，属配套 | 重切（14 文件） |
| `388a610dfb` #59511 | DFlash 的 context combine 与 anchor 进 draft CUDA graph | **延迟**：每步少几次 launch | 重切 |
| `04730e8270` #57632 | DFlash 的 context K/V 预计算进 draft CUDA graph | 同上 | 重切 |
| `fbe133ff30` #61509 | adaptive verification 的 profiling cache 不算进 CUDA graph 显存 | **容量**：graph 显存不再被多算，KV 池受益 | 重切 |
| `4135590ffe` #63431 | CUDA graph 显存 profiling 时跳过自适应验证成本测量 | 同上 | 重切 |
| `856b98415b` #62784 | 没有请求能用上 draft 的 step 跳过 drafting | **延迟**：空转 step | 重切（9 文件） |
| `37cf712552` #63251 | drafter 不越出自己的 rotary cache | **正确性** | 重切（5 文件） |
| `c4d424c2e2` #56448 | DFlash/DSpark profiling query batch 加上界 | **稳定性**：启动 OOM | 小重切 |
| `d2983f2f16` #56734 | dummy draft step 不通过过期 block-table 行写 KV | **正确性** | 小重切 |

### A5. T1：其它单点

| commit | 内容 | 收益 | 成本 |
| --- | --- | --- | --- |
| `554340f3d3` #46963 | NVFP4 KV cache 支持 SM8x + FlashInfer | **容量**：KV 压到 4 bit（推断）；前提是 Windows 上 FlashInfer 真能用 | CLEAN |
| `183625d4f9` #60219 | `--moe-backend marlin` 遇到未量化 MoE 层回退 `auto` | **可加载性**：混合量化检查点不再报错 | 小重切 |
| `9b29370524` #58950 | 8-bit 非对称 GPTQ MoE 的 w13 zero-point 分片 | **正确性** | 小重切 |
| `e5fce7b56b` #57421 | Marlin / Humming 共享 persistent workspace | **容量**：少一份 workspace | 小重切 |

### A6. Windows 层（按文件比，不按 commit 走）

| 目标 | 上游来源 | 内容 | 收益 | 成本 |
| --- | --- | --- | --- | --- |
| `vllm/v1/kv_offload/cpu/shared_offload_region.py` | v0.32.0 / v0.33.0 | `_winapi.CreateFileMapping` 建 pagefile-backed **命名 section** 取代 temp 文件；`ERROR_ALREADY_EXISTS` 当 `O_EXCL`；捕获 **1455** 给明确报错；`MADV_POPULATE_WRITE` + 1 GiB 分片 | **稳定性**：消掉「映射中的文件删不掉」和「commit limit 打爆后台 worker」两类故障 —— 直接落在当前 KV tier 的故障调查上 | 中（单文件替换 + 回归） |
| `vllm/distributed/device_communicators/shm_broadcast.py` / `parallel_state.py` | v0.33.0 | Windows 共享内存路径（v0.32→v0.33 +87 / +83 行） | **稳定性**：TP worker 建链 | 中（要拆出上游同期改动） |
| `vllm/v1/executor/multiproc_executor.py` / `v1/engine/utils.py` | v0.33.0 | Windows 多进程启动与清理（+170 / +176 行） | **启动可靠性** | 中 |
| `vllm/v1/worker/gpu_worker.py` / `vllm/utils/system_utils.py` / `vllm/compilation/compiler_interface.py` | v0.33.0 | Windows 显存查询 / 编译缓存（+98 / +114 / +111 行） | **启动速度 + 容量** | 中 |
| `fix_cutlass_msvc.py` / `requirements/windows.txt` | v0.33.0 | 只差 arm64 的 `tensor_fill.h` 修 + `triton-windows` 版本钉 | 基本已对齐，**不用动** | — |

### A7. 明确不合

| 内容 | 理由 |
| --- | --- |
| ROCm / XPU / TPU / CPU / ARM64 / RTX Spark / Rust frontend / NIXL / Mooncake / P2P / OBJ / KVCR / CI | 903 条带这类标签，其中 399 条除此之外没有主题 |
| HiSparse（27 条） | 面向 host pool + trtllm-gen，重写 `block_pool.py` / `single_type_kv_cache_manager.py`，与我们的改动正面冲突，sm_80 上无收益证据 |
| SM90/SM100 专属（XQA on SM12x、UltraQuant 4-bit KV、`fp8_ds_mla` on SM90、Humming on SM90、CUTLASS W4A8…） | 硬件不对 |
| 模型专属（GLM-5.3 / Kimi-K3 / DeepSeek-V4 / MiniMax-M3 / Nemotron / Granite…） | 约 120 条，我们不跑这些模型 |
| 整包 merge `origin/main` 或 `origin/vllm-for-windows` | 38 / 82 个冲突文件，且 vfw 会删掉我们改过的文件 |

### A8. 建议批次

| 批次 | 内容 | 条数 | 预期 |
| --- | --- | --- | --- |
| 第 1 批 | A6 第一行（`shared_offload_region.py` 对照）+ A1 的 CLEAN 四条（`a2be4d3cc7`、`ac28877f0e`、`6fa67afed9`、`79468c20ef`）+ `e161a0798c` | 6 | 先止血：故障调查 + 5 条零风险清理 |
| 第 2 批 | A1 剩余（`bc3ddb198a`、`4f52fa35ef`、`6491f481a7`、`d5051abaf1`、`19b0efce30`） | 5 | 容量 + 可加载性 |
| 第 3 批 | A2 的 pin/共享内存组 + 事件元数据组 | 7 | 把 host tier 的地基对齐 |
| 第 4 批 | A2 的恢复与重启组 + 供给与背压组 | 8 | 续写/异常路径 |
| 第 5 批 | A3 的 1→7 顺序链 | 7 | hybrid 前缀缓存正确性 |
| 第 6 批 | A4 / A5 按性能目标挑 | 5–8 | 延迟与容量 |

---

## 附录 B：执行记录（2026-11-07）

### B1. 已落地的 7 个 commit

起点 `b36a734184`，全部逐条 cherry-pick（保留上游原提交信息 + `(cherry picked from …)`），
或手工移植并在信息里说明差异。

| commit | 来源 | 结果 |
| --- | --- | --- |
| `da38ccd043` | `e161a0798c` #60269 | 直接 cherry-pick，无冲突 |
| `f9efbcd8c1` | `79468c20ef` #51565 | 直接 cherry-pick，带新测试文件 |
| `8e2bb6ab8f` | `6fa67afed9` #59759 | 直接 cherry-pick |
| `1ef69e45f5` | `a2be4d3cc7` #58961 | 直接 cherry-pick |
| `945a9e28f5` | `ac28877f0e` #60945 | 直接 cherry-pick |
| `c20c5337e8` | `bc3ddb198a` #60602 | **手工**：`ops/qsa.py` 整段应用，`qsa.py` 只取两个 hunk（第三个依赖我们没有的 fused QSA prepare） |
| `116cdf9edc` | `6491f481a7` #58430 | 代码已在树上，实际只落了上游的回归测试 |

### B2. 验证（全部在 CMP 170HX / sm_80 上跑）

| 测试 | 结果 |
| --- | --- |
| `tests/v1/attention/test_gdn_metadata_builder.py` | **15 passed** |
| `tests/v1/core/test_kv_cache_utils.py` + `test_single_type_kv_cache_manager.py` | **175 passed / 1 failed**，失败项与基线一致 |
| `tests/models/qwen4_exp/test_qsa_reference.py`（GPU 1） | **72 passed / 1 failed**，失败项与基线一致 |
| `tests/v1/worker/test_gpu_worker.py` | **18 passed**（含新增的 allocator 回归测试） |

基线对照用「`git reset --hard` 到 `b36a734184` 跑同一批用例 → 恢复」做的：那 1 + 1 个失败在
基线上一模一样，分别是缺外部文件（`test_qsa_unfused_cache_update_ignores_padded_qk`）和
`test_get_kv_cache_config_mamba_hybrid_sharing_pp_group_count_bump`，与本次移植无关。

### B3. 两个纠正（推翻了附录 A 的原始判断）

1. **`bc3ddb198a` 不是「打开 fp8 QSA KV 的开关」。** 基线在 sm_80 上跑
   `test_qsa_sparse_paged_attention_correctness` 的 14 个参数（含两个 fp8）**全过** ——
   说明 `view(torch.float8_e4m3fn)` 这条路在我们的卡上一直是通的。上游改 byte-decode 是为了
   fused writer 不在 sm_89 以下收 fp8 指针，以及 A100 上宽 tile 更快。所以它的收益是
   **性能 + 为将来的 fused prepare 铺路**，不是容量翻倍。
2. **T0 的 10 条里有 3 条我们自己已经做过**：`4f52fa35ef`（INC 分支，254c2ff5db 带入）、
   `6491f481a7`（`_scoped_allocator_max_split`）、`d5051abaf1`（`f1ad606eb9`，同一行
   一字不差）。改成重切之前先查重，能省掉三分之一的活。

### B4. 下一步（按优先级）

1. `19b0efce30`（SW block table 空 head）—— 已确认 4 个文件各 1 个冲突 hunk，需要单独一次
   重切，动 `pop_blocks_for_free` 前先读 `SingleTypeKVCacheManager` 的调用链。
2. `d5051abaf1` 的上游回归测试 `test_mamba_prefix_cache_drops_hash_block` —— 代码已有，缺测试；
   注意它用到 `_manager(..., eagle_group=...)`，我们那份测试文件里的 helper 签名可能不同。
3. 附录 A6 第一行 `shared_offload_region.py`：已读完，结论见下。

#### B4.1 关于 Windows 共享区（A6 第一行）的结论

原计划「整文件替换」不成立：我们的 461 行 vs 上游 561 行，diff 是 283 插入 / 183 删除，
其中大部分是上游 10-21 → 11-04 对这块的重构（多 shm 分片 #59546、按 worker pin #59544、
`populate_shard` 取代 `populate_only_on_creator`），**不是纯 Windows 增量**。

真正值得摘的是上游的 Windows 分支，它只有一个入口：

```python
def _open_windows_section(self, creator_memory_check):
    self.mmap_obj, self._creator = _win_open_section(self.mmap_path, self.total_size_bytes)
    if self._creator:
        if creator_memory_check is not None:
            creator_memory_check(self.total_size_bytes)
```

配合 `mmap_path = f"vllm_offload_{engine_id}"`（section 名而非路径）、`_win_open_section`
里的 `_winapi.CreateFileMapping` 与 1455 诊断，以及「section 不需要 unlink」这一条，
就可以把我们的 `_sweep_stale_regions` / `O_EXCL` / `_wait_for_file_size` 三个 Windows 专用
hack 全部拿掉。

**但这是语义变化，不只是清理**：我们现在的区域是 temp 目录里的**文件**（占磁盘，页缓存
参与），上游是 **pagefile-backed section**（占 commit）。两者在 Windows 上的容量与故障模型
完全不同，换掉以后 `_dev/docs/KV_TIER_AB_2026-11-06.md` 的结论需要重测。

顺带一个基线事实：`tests/v1/kv_offload/cpu/test_shared_offload_region.py` 在当前树上就是
**14 failed / 35 passed / 2 skipped**（133 s），失败的集中在 `madvise` 选择、`ftruncate`
清理、`barrier` 后 unlink、mp+sigkill 这些**纯 Linux 语义**的用例上。也就是说这个测试文件
还没有为 Windows 做分叉，改共享区之前要先把这批用例的 Windows 期望补上。

### B5. 本机跑测试的两个坑（会让测试假失败）

1. **`no_proxy` 里的 `[::1]` 会让 httpx 抛 `Invalid port: ':1]'`。** 任何要解析 HF 仓库的
   用例都会因此报 `Invalid repository ID or local directory specified`。解决办法是在
   `vllm`/`httpx` 导入前把 `no_proxy` / `NO_PROXY` 去掉 —— 见 `_dev/_scratch/run_test.py`。
   另外在 pwsh 里 `$env:X=...` 不会传到子进程，所以 `CUDA_VISIBLE_DEVICES` 也要在脚本里设。
2. **GPU 0 是 3090（24 GB），跑不了 fp8 QSA 用例**（要 3.12 GiB 连续 + 21.9 GiB 存量）。
   `test_qsa_reference.py` 在 GPU 0 上会有 3 个 OOM 失败，换到 GPU 1（CMP 170HX, 64 GB）
   就只剩 1 个环境失败。用例默认吃 `cuda:0`，必须显式换卡。

```powershell
# 推荐用法
.venv-flashnext\Scripts\python.exe _dev\_scratch\run_test.py --gpu 1 tests/models/qwen4_exp/test_qsa_reference.py
```

### B6. 第二批剩余 + 第三批（pin / 共享内存、事件元数据）

### B6.1 新增落地

| commit | 来源 | 说明 |
| --- | --- | --- |
| `5c93c0f629` | `19b0efce30` #61724 | 滑窗 block table 跳过空 head；4 个冲突各 1 处，按上面 B4 的预案重切完成 |
| `18bb0ef3f3` | `2bea22002d` #58497 | 共享区槽位改用 `config.parallel.rank`，不再用 `current_device_index() % world_size` |
| `eed8f98a61` | `483e0c24c7` #59545 | replicated 布局的 pre-fault 按 worker 分摊（`populate_shard`），TP=2 时启动预填充从串行变并行 |
| `f048f38d50` | 本仓库 | 给 POSIX-only 的 `mmap.madvise` / `MAP_SHARED` 加 `# type: ignore`，否则每次改这个文件 mypy 钩子都挂 |
| `7d4041d572` | `550c1cbb8b` #59703 | 占位事件保留 group 分类（`OffloadingEventsTracker` 收 `group_specs`） |
| `1b84f5c89c` | `6af9fc27fc` #59855 | 挂起的 promotion 也带事件元数据 |

`5c93c0f629` 与 `eed8f98a61` 的冲突都在「上游新功能 vs 我们自己的本地栈」的接缝上：
前者是 `HiSparseResidentManager.pop_blocks_for_free`（我们把它折叠进 `req_to_blocks`，上游另有一条 residency row），
保留了我们的结构并注明基类已经 trim；后者是 import 块（我们多 `current_platform`，上游多 `host_unregister`）。

### B6.2 验证

| 测试 | 结果 |
| --- | --- |
| `tests/v1/core/test_single_type_kv_cache_manager.py` | **50 passed** |
| `tests/v1/core/test_kv_cache_utils.py` | **127 passed / 1 failed**（既有） |
| `tests/v1/kv_offload/test_factory.py` | **47 passed** |
| `tests/v1/kv_offload/cpu/test_manager.py` + `test_events.py` | **100 passed** |
| `tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py` | **308 passed / 3 failed**（三条基线全挂，已逐条对照） |
| `tests/v1/core/prefix_cache/test_mamba_eagle_resume_checkpoint.py` | **13 passed** |

`19b0efce30` 自带的 `test_populate_shard_prefaults_only_its_share` 原本只 patch `_madvise_populate_write`，
在 Windows 上 `_get_populate_write_fn` 直接返回 fallback，断言拿到空列表。改成两个实现都 patch、
只把 madvise 专有的那一页 probe 按平台加减，这样分片**偏移**在两种平台都被覆盖。

### B6.3 三条新的判断修正

1. **`70fc359d25`（#57453）树上已有**，连它带的测试都在 —— 这是第 4 条查重命中。
2. **`d5051abaf1`（#58368）的回归测试也早就在树上**（`test_mamba_prefix_cache_drops_hash_block`，
   和 `f1ad606eb9` 一起进来的），所以 T0 第 6 条彻底关闭：代码和测试都不缺。
3. **`5341b5ba7d`（#59544）不能单独拿。** 我们树上的 pin 逻辑是内联在 `cpu/gpu_worker.py` 里的
   `pin_mmap_region`；上游在 10-09 的 `b027ac8312`（#51956，XPU host registration）先把它抽成
   `cpu/host_register.py`，#59544 再在这个新文件上做「只 pin 自己的槽位」。要拿就得先搬
   `b027ac8312`（6 文件）。
   更关键的是：**我们在 Windows 上默认根本不 pin** —— `pin_mmap_region` 开头
   `if sys.platform == "win32" and VLLM_KV_OFFLOAD_PIN_MMAP != "1": return`，注释记录了一次
   长上下文 run 在 pinned 情况下 fault、pageable 下稳定。所以 #59544 的收益对当前默认配置是 **0**，
   只在重新打开 pinning 时才兑现。同理 `21f4b6dc84`（#59546，region 拆成多个 shm 文件）在
   Windows 上 `num_segments` 恒为 1，是纯 Linux 优化。

### B6.4 下一步

第四批按 A2 的「恢复与重启」（`921ed7fa11`、`a64fc94081`、`6f51433838` CLEAN、`14aefcd4f9`）
和「供给与背压」（`2b1f75c80f`、`02653fa22c`、`e113018f50`、`1d3f05aadb`）走 —— 这两组正是
续写/异常路径，和我们 tier 的现状对得上。做之前先按 B6.3 的方式查重，并注意 `6f51433838` 是 CLEAN。

共享区那件事（B4.1）见 B8：测试补齐了（42 passed / 12 skipped），section backing 也做了，
但**默认仍是文件** —— section 按整个大小吃 Windows 的 commit 上限，和你正在查的 1455
是同一笔账，所以只留成 opt-in。

### B7. 第四批（恢复与重启、供给与背压）

#### B7.1 新增落地

| commit | 来源 | 说明 |
| --- | --- | --- |
| `7df7e64bf1` | `6f51433838` #63010 | 请求从 token 0 重启时复位 store cursor（CLEAN） |
| `29d1273dd0` | `921ed7fa11` #60810 | 续写会话的 block table 在新回合整体替换而不是追加（两个 connector 都改） |
| `652cc8c68d` | `a64fc94081` #60574 | 同 step 内 preempt+reload 时，本 step 新发出的 load 不被当成待 flush 的 store |
| `2f1401ce5e` | `1d3f05aadb` #63652 | 含 null block 的滑窗 chunk 不落盘 |
| `ba61e3584c` | `e113018f50` #61050 | LRU 批量 store 不再丢掉运行中请求的前缀 |

`29d1273dd0` 把 `utils.yield_req_data` 的第三个返回值从「是否被抢占」换成「是否是整张表」
（`is_full_table`），三个消费者都跟着改；`nixl/base_scheduler.py` 忽略该位，不受影响。

`652cc8c68d` 里上游用 `assert any_job.is_store or any_job.is_sync_load`，而我们的
`TransferJobStatus` 没有 `is_sync_load`（sync-load 是上游另一个 PR 带来的）。
我们的 load 创建点仍是「没有其他 job 时才发」，所以剩下的必然是 store，断言收敛成
`assert any_job.is_store` 并写了注释说明来由。

`2f1401ce5e` 的冲突正好压在 store-on-evict 那段：上游在 `new_offload_keys.append` 前插了
null-block 守卫，我们的 HEAD 在同一位置有 `if defer_store: _register_evict_chunk(...)`。
合并顺序是**先守卫、再延迟登记、最后 append** —— 含 null block 的 chunk 既不该立即存，
也不该登记为待驱逐。

#### B7.2 三条因依赖缺失而暂缓

`2b1f75c80f`(#61780)、`02653fa22c`(#59140)、`14aefcd4f9`(#62929) 全部依赖
`vllm/v1/kv_offload/tiering/backpressure.py`，而上游是在 `23e26e0588`(#50045，
**2026-09-18**) 才加的这个模块 —— 和我们的分叉点同一天，我们这边从没拿到过，
`git grep backpressure` 在 `vllm/v1/kv_offload/` 下零命中。

所以这三条不是「重切」而是「先补一个子系统再改」。它们解决的是二层 tier 写失败时的
背压与按比例丢弃，只有在启用 secondary tier 时才有意义；只跑 host（CPU）tier 时不受影响。
建议等真要上二层 tier 时，把 `23e26e0588` 当作一次功能移植单独评估。

#### B7.3 验证范围说明

`tests/v1/kv_connector/unit/test_offloading_connector.py` 是 e2e 套件（12 个用例，要现成
下载 Llama-3.2-1B / gemma-3-1b / mamba-130m / Falcon-H1-0.5B / mamba-1.4b 等模型），
在本机跑会卡在模型获取上，**本轮没有跑**。

有效信号：

| 测试 | 结果 |
| --- | --- |
| `tests/v1/kv_offload`（除 `cpu/test_shared_offload_region.py`） | **561 passed / 15 failed / 2 skipped**（15 条基线同挂） |
| `offloading_connector/test_scheduler.py` | **316 passed / 3 既有失败** |
| `simple_kv_offload/test_scheduler.py` | **55 passed** |
| `kv_offload/cpu/test_manager.py` + `cpu/policies` | **75 passed** |

那 15 条是 4 个 `test_canonical_layout::test_cross_topology_roundtrip` 加 11 个
`test_fs_tier`（文件系统二层 tier 的 `O_DIRECT` / POSIX 文件语义），已用
「reset 到上一 commit 跑同一批 → 恢复」确认基线一致。

### B8. 共享区：先让测试在 Windows 上有意义，再加第二种 backing

#### B8.1 测试从 14 挂到全绿

`tests/v1/kv_offload/cpu/test_shared_offload_region.py` 一直断言 Linux 语义：
`/dev/shm` 路径、**映射期间 unlink 文件**（Windows 直接 WinError 32）、`madvise`
探测、fork 出来的子进程。原来 **14 failed / 35 passed / 2 skipped**，其中两个
multiprocessing 用例还会把整个文件拖到一个跑不完的状态（133 s，看起来像卡死）。

处理方式：

- 9 条纯 POSIX 语义的用例在 Windows 上 `skipif`，reason 写明具体是哪一种；
- 4 条 pinning 用例改成走真实开关：`VLLM_KV_OFFLOAD_PIN_MMAP=1`（Windows 默认关）；
- 现在 **42 passed / 12 skipped，10 s**。这 12 个 skip 是「Windows 上没有这个语义」，
  不是「没测」，仍然覆盖了 creator/joiner、跨 worker 布局、populate 分片、清理。

#### B8.2 新增第二种 backing（opt-in）

`VLLM_KV_OFFLOAD_WIN_SECTION=1` 时，共享区改成**pagefile 支撑的命名 section**：
`CreateFileMappingW(INVALID_HANDLE_VALUE, ..., name)` + `MapViewOfFile`，
creator 由 `GetLastError() == ERROR_ALREADY_EXISTS(183)` 判定（等价于 POSIX 的
O_EXCL 选举，但没有等待循环、没有残留文件）；映射对象用一个只暴露 `buffer()`
和 `close()` 的 `_WinSection` 包装，代码里只有一个 `_as_buffer()` 分支要顾。

**默认仍然是文件**，原因是账算不过来：section 会在创建时按整个大小占用 Windows
的 commit 上限，未开大 pagefile 时直接 1455；文件 backing 没有这个要求。所以要的是
「有得选」而不是「换掉」。1455 会翻译成一句人话（调大 pagefile 或去掉这个环境变量）。

验证（`_dev/_scratch/check_win_section.py`，两种 backing 各跑一遍）：
creator 各一个、写入互相可见、creator 先 close 之后另一边的映射仍然可读；
pytest 里也加了一条 `test_win_section_backing_shares_writes`。

**没有做的事**：没有做成默认、没有在 2 卡上真跑一次 TP=2 的 KV tier。`_WinSection`
的 `MapViewOfFile` 地址是进程内的，跨进程共享靠的是同名 section —— 单进程内的
验证过了，跨进程的等价断言就是上面那条 swap 掉 backing 的用例，但真正的双卡起服务
还没试。

### B9. 验证环境的一个坑（影响之前所有批次的可信度）

#### B9.1 发现

跑共享区那个 opt-in 改动时，traceback 里的路径是
`.venv-flashnext\Lib\site-packages\vllm\...`，而不是 checkout。查下来：

```text
site-packages\vllm\            真实目录，2026-10-21 的快照，没有当天任何改动
site-packages\vllm-...dist-info\direct_url.json = file:///D:/code/vllm-windows
```

也就是说这个 venv 曾经是 editable 安装，后来被一次**非 editable 的安装覆盖**，
`site-packages\vllm` 变成一个真实的旧目录。它不影响 checkout 里的 git 状态，
但会**静默地赢在 import 优先级上**：

- `python -m pytest` / `python -m vllm...`：cwd 在 `sys.path[0]`，用的是 checkout ✓
- `python <某个脚本>.py`：`sys.path[0]` 是脚本所在目录，用的是 site-packages 的旧副本 ✗
- `vllm` 控制台脚本：同理，用的是旧副本 ✗

我用的 `_dev/_scratch/run_test.py` 属于第三种，所以**本文件 B6.2、B7.3 里那些
「N passed」全部是对 10-21 的旧副本测出来的**。那些数字不是假的（测试文件本身在
checkout 里，确实跑了），但它们证明不了当天改的源码。

#### B9.2 修正与复测

`run_test.py` 现在在 pytest 之前把 checkout 插到 `sys.path[0]`，并支持
`CHECK_VLLM_PATH=1` 打印实际 import 到哪个文件。用修好的 runner 复测：

| 测试 | 旧副本结果 | checkout 结果 |
| --- | --- | --- |
| `tests/v1/kv_offload`（全目录） | 561 passed / 15 failed | **602 passed / 15 failed / 14 skipped** |
| `offloading_connector/test_scheduler.py` | 316 passed / 3 failed | **316 passed / 3 failed**（同三条既有失败） |
| `core/test_kv_cache_utils.py` + `core/test_single_type_kv_cache_manager.py` + `simple_kv_offload/test_scheduler.py` | — | **232 passed / 1 failed**（既有 mamba pp 那条） |
| `qwen4_exp/test_qsa_reference.py` + `test_qsa_pre_indexer.py`（GPU 1） | — | **72 passed / 17 failed** |

QSA 那 17 条也在基线（`f9efbcd8c1`，QSA 移植之前）复现：**17 failed / 71 passed**，
移植后 72 passed、失败数不变 —— 移植只多过一个、没有引入新失败。

结论：**四项已落地批次的结论不变**，只是当时的原始数字要用上表替换。
`site-packages\vllm` 这个旧副本本身建议清掉（重装 editable 或删目录），否则从
子目录跑任何脚本都会拿到旧代码；这件事没有替你做，因为它动的是你本机的环境。

### B10. 端到端跑一次 TP=2 + host KV tier

单测之外唯一能证明「这批改动在这台机器上真的能跑」的办法，是起一个真服务。
用的是 `facebook/opt-125m`（本机缓存里唯一能补全的小模型，45 s 下完），
两张 CMP 170HX（`CUDA_VISIBLE_DEVICES=1,2`），`--tensor-parallel-size 2`，
`OffloadingConnector` + `cpu_bytes_to_use=512MB`，`--enforce-eager`。

#### B10.1 成功验证的部分

```text
[shared_offload_region] Reclaimed stale offload region ...          ← 上次被 kill 留下的文件被扫掉
[shared_offload_region] Created mmap file ... (0.54 GB)             ← TP1 抢到 creator
[shared_offload_region] Opened existing mmap file ...               ← TP0 作为 joiner 接上
[gpu_worker] Skipping mmap host registration on Windows ...
kv_offload_total_bytes_total{transfer_type="GPU_to_CPU"} 5.66e+07   ← 8 个请求存了 56 MB
kv_offload_store_size_count 16
```

- **跨进程共用一块区域成立**（这才是 B4.1 最担心的那件事），而且第二次运行时
  creator 变成了 TP1、TP0 当 joiner —— 两个方向都能工作；
- GPU→CPU 的 store 路径通，`cudaMemcpyAsync` 到 mmap 区域没有报错；
- 上一轮被强杀留下的 535 MB 区域文件被下一次启动扫掉了（`Reclaimed stale ...`），
  这正是为 Windows 不能 unlink 映射文件而加的那套逻辑。

#### B10.2 回填路径：一开始以为坏了，其实是 tier 太小

第一版探针只看到 `CPU_to_GPU = 0`，当时怀疑是这批改动弄坏了 load 路径。
两个实验把它定性了：

1. **回到基线复现**：`git reset --hard b36a734184`（本次任何改动之前）跑同一个探针，
   结果逐字节相同 —— `stored=615776256`、`loaded=0`。所以不是这批改动引入的；
2. **真正的原因**：`cpu_bytes_to_use=512MB`，而探针写了 **615 MB**。host tier 比工作集还小，
   LRU 正好把最早写入的 prompt 0 挤掉，回放自然 MISS。

把 tier 加到 2 GiB、其他不变，同样的探针立刻出现回填：

```text
9 个互不相同的 ~1000 token prompt：
  GPU_to_CPU 累计 547,356,672 bytes
  回放 prompt 0 之后：
  CPU_to_GPU 累计  68,419,584 bytes   ← prompt 0 的 KV 从 host tier 装回 GPU
```

所以端到端 **store 和 load 两条路径都通**，TP=2、两张 CMP 170HX、Windows 上成立。

留一条给调参的结论：**host tier 必须大于你期望复用的工作集**，否则 LRU 会先把
你想命中的那些 chunk 淘汰掉 —— 指标上表现为「一直在存，从来不读」。

顺带记两个观察，都还没定性：

- 有 0 字节的 `vllm_offload_<engine-id>.mmap` 残留（那一轮正常 store 了 56 MB），
  说明「赢了 O_EXCL 但没走到 ftruncate」这个窗口被踩过；不影响功能，下次启动会 sweep；
- `kv_offload_cpu_cache_usage_perc` 存了 56 MB 后仍是 0.0。看代码
  `num_used = allocated - free - evictable`，存完的 chunk 归入 evictable，0 是指标定义。

启动这套环境踩的三个非代码坑也记一下：从脚本里起 `api_server` 要先 pop 掉 `no_proxy`
（profile 会追加 `[::1]`，httpx 抛 `Invalid port: ':1]'`）；`VLLM_USE_FLASHINFER_SAMPLER=0`，
否则 FlashInfer 采样器 JIT 的 `CreateProcess` 会失败；NCCL 走
`VLLM_NCCL_SO_PATH=C:\nccl-windows\install\bin\nccl.dll`，日志里应出现
`Using ['PYNCCL'] all-reduce backends`。

### B11. 让 Windows 在最后一个 worker 关闭时自己删掉区域文件

B10 那次 TP=2 里最刺眼的一条：**每次跑完都留一个和区域一样大的文件**（这次 535 MB，
配置 2 GiB 的话就是 2 GiB），只能等下一次启动的 sweep 去收。根因是 Windows 不允许
删除还有映射的文件，原来的实现只能「留着，下次启动再删」。

改用 `FILE_FLAG_DELETE_ON_CLOSE` 之后就等价于 POSIX 的「unlink 后仍可读写」：

- 名字在有 worker 持有期间**一直可以按名字打开**，所以晚到的 worker 照样能 join；
- 最后一个 handle 关闭时内核自动删文件 —— 连强杀都不用管。

实现上是把 `os.open` 换成 `CreateFileW`（`GENERIC_READ|GENERIC_WRITE`、
`FILE_SHARE_READ|WRITE|DELETE`、`FILE_FLAG_DELETE_ON_CLOSE`），再用
`msvcrt.open_osfhandle` 转回 fd 交给 `mmap`；`_open_region_fd(path, create)` 在
POSIX 上仍是 `os.open`。

**顺带必须去掉的一步**：原来在打开前会 `_unlink_quietly(self.mmap_path)`，用来清上一次
的残留。加了 `FILE_SHARE_DELETE` 之后这个 unlink 会**对着活着的区域成功**，把名字从
目录里摘掉，后续 worker 就 join 不上了 —— 第一次跑测试就是三条用例（`joiner_flag_not_set`、
`cleanup_non_creator_all_effects`、`creator_flag_set_on_first_open`）同时红，才定位到它。
现在删残留交给 delete-on-close，`_sweep_stale_regions` 只负责老版本/老实现留下的文件。

`cleanup()` 里 creator 显式 unlink 的那段在 Windows 上也一并关掉（同样会摘名字），
交给内核。

验证：`test_file_removed_when_last_worker_closes`（第一个 worker 关闭后文件仍在、
最后一个关闭后文件消失），加上真起一次 TP=2 然后**强杀**全部进程 —— `%TEMP%` 里
`vllm_offload_*.mmap` 数量 **0**（改之前是每跑一次留一个）。

### B12. UMBP 那三个 commit：决定不做

按上次说的先看耦合度，结论是**不做**，理由两条，都查过了：

1. **上游自己也还没接上**。`git grep UMBPStoreConnector` 在整个上游 `vllm/` 里只命中
   `umbp/__init__.py` 自己 —— 没有任何 factory/registry 引用它。序列到分叉点为止只有
   `[1/10]`、`[2/10]`、`[3/10]`、`[4/10]` 四个 commit（`a97d19d792`、`82b7dad5e3`、
   `c0f9fff649`、`51d43b3683`），剩下 6 个还不存在；
2. 因此拿 1~4 进来只会得到**约 5k 行没人能调用的代码**（part 1 本身是纯新增 8 个文件
   1797 行，part 2/4 还是测试），运行期收益为 0，却要跟着上游后续 5~10 一起改。

等上游把 backend 接上（`kv_connector` 能被选到）再整链一次性拿，那时才有意义。
