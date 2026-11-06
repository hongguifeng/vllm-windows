# KV 主机层写回（write-back）设计草案 — 2026-11-06

目标：把"每步写通"改成"淘汰时写"，让不产生淘汰的负载（单轮长 prompt、扫描类批处理）
**完全不付写税**，同时保留多轮会话的回读收益。

本文只写设计和验证方案；`vllm/` 未改动。

## 1. 先讲清楚税是什么（实测）

同一个服务、同一批冷 prompt（位置 0 加唯一 tag，验证 `cached_tokens == 0`），5 次取中位：

| 臂 | 6,916 tokens | 29,467 tokens | 写入字节 |
|---|---|---|---|
| tier 关 | 1,390 ms | 5,867 ms | — |
| tier 开，每步写（现状） | ~1,700 ms | 6,358 ms | 4.22 GB / 臂 |
| tier 开，`store_threshold=2`（**一个字节没写**） | 1,547 ms | **5,890 ms** | **0** |

两个结论：

1. **29.5K 那一列是可信的**（±0.5%）：写 973 MB → 慢 466 ms，
   等效 **2.09 GB/s**。零写入时税消失（+0.4%）。**税 ∝ 写入字节**。
2. 6.9K 那一列噪声 ±10%（同一臂内 1.38~1.73 s 都出现过），
   之前写的"+12%"不可靠；不要再引用它。

注意 2.09 GB/s 不是带宽上限（回读方向实测 2.6 GB/s），所以税不是"PCIe 打满"，
更像 D2H 提交把引擎线程拖住，或写目标页是 pageable 导致逐页处理。

## 2. 写回到底买什么（先把常见误解排掉）

误解："写回把拷贝挪到淘汰时，总量不变，所以没用。"

稳态下总字节确实相近（每个块最终都会被写一次），但**写回改变的是谁付钱、什么时候付**：

| 负载 | 写通 | 写回 |
|---|---|---|
| 单轮 30K 扫描，池子装得下（不淘汰） | 付 973 MB 的税 | **付 0**（永不淘汰 → 永不写） |
| 4 条 262K 会话把池子挤爆 | 每条 prefill 都付税 | 只在真正淘汰时付 |
| 同一前缀反复命中 | 写一次（必要） | 写一次（淘汰时） |

所以写回的真正卖点是 **"tier 对不需要它的负载不再收税"**，
而不是"税变成零"。这条价值在我们这台机器上很具体：单卡 262K 池、
一次 30K 的 capex 分析跑完就结束，现在开 tier 纯亏 8.8%。

## 3. 三条捷径都试过，都不通

1. **`SimpleCPUOffloadConnector` + `lazy_offload=True`**（树里现成的"沿 free 队列存近淘汰块"）：
   eager 先挂 `assert block_size % hash_block_size == 0`（GDN 组 12 vs hash 单元 16）；
   lazy 在第一个请求 IMA。**对我们这种混合布局不兼容**，不是配置问题。
2. **pinned region**（`VLLM_KV_OFFLOAD_PIN_MMAP=1`）：warmup 期 IMA
   （`gpu_worker.py:938`），与我们几月前关掉 `cudaHostRegister` 的记录一致；
   而且 16 GiB 常驻 pin 会吃掉 ~53–57 GiB pin 预算的一大块。
3. **"存到 finish 再写"**（30 行策略改动）：省掉 prefill 期的税，但税会整体压到
   最后一步之后（ITL 尖峰）；且 SWA 组不能延后（滑窗内容过期即错），
   我们模型里有 `SlidingWindowManager`，只能对非 SWA 组延后 —— 省不下全部字节。
   作为**降级方案**保留，可先做，一小时内能测。

## 4. 设计：注册在计算时，存储在淘汰时

### 4.1 状态

```python
@dataclass
class PendingChunk:
    req_context: ReqContext          # 原请求的上下文（prepare_store 需要）
    keys: dict[int, OffloadKey]      # group_idx -> chunk 键
    blocks: dict[int, tuple[int, ...]]  # group_idx -> 该 chunk 的 GPU block id
    registered_step: int             # 防止当步就存（块可能还在被写）

self._pending_chunks: dict[int, PendingChunk]   # block_id -> chunk（每块索引一次）
self._pending_jobs: dict[int, PendingChunk]     # job_id -> chunk（在飞）
self._evict_cursor: KVCacheBlock | None         # 扫描游标
self._store_credits: int = 4                    # 同时在飞的上限
```

### 4.2 注册（改 `_build_store_jobs`）

现状：算出 chunk 的 keys/block_ids 后立刻 `prepare_store` 并提交 job。

写回模式下：**只登记，不提交**。

```python
for group_config, group_state in zip(groups, req_status.group_states):
    for chunk_idx in range(start, num_chunks):
        key = group_state.offload_keys[chunk_idx]
        blocks = group_state.block_ids[chunk_idx * bpc : (chunk_idx + 1) * bpc]
        pending[chunk_idx].keys[group_idx] = key
        pending[chunk_idx].blocks[group_idx] = tuple(b for b in blocks if b)
        for b in blocks:  # 同一 chunk 的块都指回它
            self._pending_chunks[b] = pending[chunk_idx]
```

- 仍然推进 `group_state.next_stored_chunk_idx`（登记即视为已"处理"），
  否则下一步会重复登记。
- 键已存在（`manager.lookup(key) == HIT`）就不必登记：已经在主机层了。
- `registered_step` 记当前 step；**至少下一步才允许真正写**。

### 4.3 淘汰扫描（新函数，每步在 `build_connector_meta` 里调用）

> 实际实现与这里的草稿不同：游标改成了**队头窗口**，另加了**级联排队**。
> 以 §5.1 和代码为准，本节保留为设计记录。

```python
def _build_eviction_store_jobs(self) -> dict[int, TransferJob]:
    if not self._pending_chunks or self._store_credits <= 0:
        return {}
    jobs = {}
    seen: set[int] = set()
    cursor = self._evict_cursor
    for node in self._gpu_block_pool.free_block_queue.iter_blocks_after(cursor):
        if self._store_credits <= 0:
            break
        chunk = self._pending_chunks.pop(node.block_id, None)
        if chunk is None:
            self._evict_cursor = node
            continue
        key = id(chunk)
        if key in seen:            # 同 chunk 的其它块
            continue
        seen.add(key)
        if chunk.registered_step >= self._step_counter:
            self._pending_chunks[node.block_id] = chunk   # 放回去，下一步再说
            continue
        # 1) 把该 chunk 的所有块钉住（已在队列里的出队，在用的只加引用）
        all_blocks = [self._gpu_block_pool.blocks[b] for bs in chunk.blocks.values() for b in bs]
        self._gpu_block_pool.touch(all_blocks)
        # 2) 按现有 prepare_store 语义整 chunk 存
        out = self.manager.prepare_store(list(chunk.keys.values()), chunk.req_context)
        if out is None or not out.keys_to_store:
            self._unpin(all_blocks)   # 立刻放回
            continue
        # 3) 组 src_spec（与 _build_store_jobs 相同的 group_sizes/block_indices 规则）
        job_id = self._generate_job_id()
        self._jobs[job_id] = TransferJobStatus(..., is_store=True, keys=set(out.keys_to_store),
                                               fenced_block_ids=[b for ...], deferred_fence_block_ids=[])
        self._pending_jobs[job_id] = chunk
        jobs[job_id] = TransferJob(...)
        self._store_credits -= 1
        self._evict_cursor = node
    return jobs
```

要点：

- **只有"走到 free 队列头部附近"的块才会被写**：不淘汰 → 不写 → 不付税。
- `touch` 保证拷贝期间块不会被发出去改写（这是 merlin 的"借用引用"）。
- 拷贝完成后（`update_connector_output` 里 `pending_count == 0`）：
  `self.manager.complete_store(...)`，然后
  `self._gpu_block_pool.unpin_blocks(all_blocks, self._on_evicted_block_reused)` ——
  这个现有 API 的 docstring 就是为这件事写的：
  "Release references to blocks that stay readable until reused ... joins the tail of the
  free queue ... on_reuse fires when get_new_blocks hands a block out"。
  watcher 里把块从 `_pending_chunks` 摘掉、释放 credit。
- `prepare_store` 返回 None（主机层满 / 淘汰失败）→ 直接 unpin，块照常参与淘汰，
  **不影响调度正确性**。

### 4.4 不变量

1. **不写未 committed 的块**：注册只发生在 `num_offloadable_tokens` 覆盖的 chunk 上，
   且 `registered_step < 当前 step`。
2. **chunk 原子**：一个 chunk 的所有块一起 touch、一起存、一起 unpin；
   不会出现"存了半块"。
3. **不改变淘汰顺序**：扫描只读队列，`touch` 只影响被选中的那几个块；
   未命中的块保持原位。
4. **信用上限**：在飞 job ≤ 4，钉住的块 ≤ 4×chunk 块数，
   防止把 free 队列掏空导致分配失败（`free_block_queue` 里还有大量正常块兜底）。
5. **请求已结束也能写**：注册表不随请求结束而清理（这正是最该保留的前缀），
   只随块被复用/主机层驱逐而失效。
6. **SWA 组**：保持现有每步写（`is_sliding_window` 分支不动），
   因为滑窗块的 KV 在淘汰前就可能已经过期。写回只对非 SWA 组生效。

### 4.5 与现有机制的关系

| 机制 | 交互 |
|---|---|
| `jobs_to_flush`（块被重新分配时强制等待） | 我们的块被 `touch` 住，不会被重新分配；watcher 兜底 |
| preemption flush | 抢占时把该请求的在飞 job 加入 flush（沿用现有逻辑） |
| CoW / boundary state（`_build_partial_tail_store_jobs`） | 不动，继续每步写 |
| DFlash2 / EAGLE 组（`is_eagle_group`） | 继续每步写（暂不写回，先做小范围） |
| PP2 | 每 rank 各自维护注册表与游标；`num_workers` 的 pending_count 机制不变 |

## 5. 验证方案

### 5.1 税（首要目标）

同一批冷 prompt，三臂：tier 关 / 写通 / 写回。

- 期望：写回在"池子不淘汰"的扫描负载上 ≈ tier 关（29.5K 6,358 → ~5,890 ms）；
- 6.9K 因噪声不参与判定。

### 5.2 恢复（不能退化）

沿用 B 组序列（24K 会话 → 两条 32K 压力请求 → follow-up）：

- 期望：`cached=23,520`、TTFT ~600 ms 与写通持平；
- 且 `store_bytes` **只等于被淘汰的块**，而不是全部算过的块。

### 5.3 正确性

1. 同一长 prompt、tier 开/关，贪心解码 `max_tokens=64` 的输出 token **逐一相同**
   （temperature 0）。
2. 交替负载：A 会话 → 压力 → A 会话，重复 5 次，输出稳定且 `cached_tokens` 单调。
3. 抢占场景：`max_num_seqs` 压到 1 + 两条并发，观察无断言、无 IMA。
4. 长跑 10 分钟混合负载，`/metrics` 里 `allocation_failure` 为 0。

## 5. 里程碑 1：已实现并实测（2026-11-06 夜）

开关：`kv_connector_extra_config: {"store_on_evict": true}`（默认关），
启动脚本走 `-KvOffloadStoreOnEvict`。实现落在
`kv_connector/v1/offloading/scheduler.py`（注册 + 队头窗口扫描 + 引用/信用 +
完成回调），`offloading_connector.py` 只加了一个 `bind_gpu_block_pool` 转发。

### 5.0 默认值与开关（2026-11-07 起）

启动脚本的默认值已经改成"tier 开 + 写回"：

```powershell
# 默认：16 GiB 主机层 + 写回
.\start_qwen38_flash_next.ps1 -Port 9402 -Gpu 2 -KvGiB 4 -MaxLen 32768

# 纯批处理（不指望复用）：关掉 tier
.\start_qwen38_flash_next.ps1 -Port 9402 -Gpu 2 -KvOffloadGb 0

# 想复现旧的写通行为做对照：保留 tier，关写回
.\start_qwen38_flash_next.ps1 -Port 9402 -Gpu 2 -KvOffloadWriteThrough
```

现有实例启动日志里应能看到
`'cpu_bytes_to_use': 17179869184, 'store_on_evict': True`。
默认值实测：A1 冷 → 两条 30K 压力 → A2 回读 `cached=23,520 / 693 ms`，
`load 812 MiB`，与显式开参数时一致。

### 5.1 实现中踩到、必须记下来的四件事

1. `SchedulerOffloadConfig` 没有 `extra_config`，开关要从 `spec.extra_config` 读。
2. CPU manager 在请求 finalize 后**拒绝新 key**（`New cache keys observed after
   request finalization`）——写回必须给 manager 一个合成 `ReqContext`
   （`on_new_request`），完成时 `on_request_finished` 收尾，不能用原请求的 context。
3. **扫描不能沿整条 free 队列走**：第一版从队头一路走到队尾，结果请求一结束就把
   整段写掉（3.32 GB，等于把写通又做回来了）。正确做法是每步只看**队头 16 块**
   （`store_on_evict_window`）——那才是分配器下一步要发的块。
4. 队列顺序：带 hash 的缓存块 `append` 到**队尾**，无 hash 的块 `prepend` 到**队头**，
   且同一前缀链里"越靠后的块越靠前"。所以淘汰顺序是**倒着**从前缀尾部开始的。

### 5.2 税：大池（404K tokens），5 次中位

| 臂 | 29,467 tokens 冷 prefill | 写回任务 |
|---|---|---|
| tier 关 | 5,869 ms | — |
| tier 开，写通 | 6,358 ms（+8.3%） | — |
| tier 开，写回（队头窗口） | 5,930 ms（+1.0%） | **0**（不淘汰 → 不写） |
| **tier 开，写回 + 级联** | **5,937 ms（+1.2%）** | **0** |
| 同配置复验（3 次，最终代码） | 5,979 ms（+1.9%），稳态 5,966–5,979 | **0** |

首条是冷启动离群值（6,364 ms），稳态 5,926–5,946 ms。
写回在大池上**一个字节都不写**，税从 +8.3% 降到 +1.2%（剩下的 1.2% 是
eager 的 partial-tail 与 SWA 组，见 5.4）。

### 5.3 回读：小池（52.8K tokens），A1 → 两条 30K 压力 → A2

**加级联后，第一轮（全新进程）就命中**：

| | TTFT | cached |
|---|---|---|
| A1（冷） | 5,297 ms | 0 |
| P0 / P1（压力） | 6,329 / 6,508 ms | 0 |
| **A2（回读）** | **642 ms** | **23,520** |

`load 812.1 MiB`，与写通完全一致（写通那次是 4,917 → 600 ms / 812 MiB）。

加级联**之前**第一轮是 `cached=0`、`load=0`，第二轮才命中 23,520 / 430 ms。
原因见 5.1 第 4 条：淘汰从前缀尾部倒着走，而前缀命中要求从 chunk 0 起连续；
级联把 0..N 一起排队、按 chunk 号升序每步排 2 个，所以第一轮就能用。

### 5.4 还没省掉的写量

大池上每请求仍有 **255,467,520 字节（243.6 MiB，0.44 s）**，三轮请求累计
766 MB，恰好 3 × 255 MB —— 每次请求固定一笔。

**它不是 partial-tail。** 实测：把 partial-tail 也接进写回（`store_on_evict_tail`）
之后，这 255 MB 一分没少、写回任务仍然 0 个。这笔开销来自
`_build_aligned_boundary_store_jobs`：混合模型每个前缀边界要拷一份
**CoW 源组（mamba/GDN 状态）快照**，源是活的边界快照，不能延后
（延后就没得拷了）。所以这条路径**不适合写回**，尝试已撤回。

剩下可动的：

- 6/7 个组是 SWA/eagle，仍在每步写（大池上约 128 MiB/请求量级）——
  SWA 块「滑窗过期即错」，不能延后；eagle 组可以试。
- 窗口 / credit / cascade 上限调参（当前 16 / 2 / 64）。

### 5.6 结论（诚实版）

- **写回把税消掉了**：29.5K 冷 prefill 5,937 ms，比写通快 421 ms，只比 tier 关慢 1.2%。
- **回读能力保留且第一轮就生效**：642 ms / 812 MiB，与写通持平。
- 这套改动值得默认打开的前提：剩下那 128 MiB/请求的 eager 写量也要处理掉；
  在那之前建议**多轮会话开、单轮扫描关**。

## 6. 工作量与风险

- 新增 ~300–400 行（注册表 + 扫描 + 引用/信用 + flush 接线），
  改动集中在 `kv_connector/v1/offloading/scheduler.py`，并复用现有
  `iter_blocks_after` / `touch` / `unpin_blocks` / `prepare_store`。
- 开关：`kv_connector_extra_config: {"store_on_evict": true}`，默认关。
- 最大风险：chunk 的块在 `touch` 前已被别的 step 分配走。
  缓解：注册发生在 compute 之前的调度期，扫描与分配在同一个调度线程里串行，
  队列遍历时块还在队列里就是安全的；`_pending_chunks.pop` 是原子语义（单线程）。
- 次风险：`unpin_blocks` 的 watcher 是单槽（`_reuse_watchers[block_id]`），
  与 hisparse 冲突 —— 两者不会同时启用，代码里加一句断言。

## 7. 待评（会诊）

brief 已写好：[`_dev/consultations/astra_brief1.md`](../consultations/astra_brief1.md)。
2026-11-06 22:2x 尝试跑会诊，`pi` 的 `llmproxy` 三个模型全部不可用
（`gpt-6-astra` / `gpt-6.1-sol` → "Model is unavailable"；
`claude-opus-5-5` → `401 Invalid token`），所以本文的设计**没有经过外部评审**，
上线前建议补一次。
