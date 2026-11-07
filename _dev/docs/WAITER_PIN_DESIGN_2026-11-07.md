# 4.2 等待者 pin — 设计与实现（2026-11-07）

> **结论：已删除，不采纳。** 机制实现过、单测通过，但端到端实测 pin 一次都没触发（原因见下），
> 代码已全部回退到 `1ab59d15df`。本文保留为**负结果记录**，避免以后有人再试一遍。

目标：等待中的请求在排队期间**保住**它命中的前缀块，避免"它还没被调度，块就被别的请求按
LRU 淘汰，下一轮整段重算"。

状态：**已实现过 → 实测无效 → 已删除。**

## 问题复述

请求 B 在 `self.waiting` 里排队时并不持有块；它的命中块在 free 队列里（或被正在跑的 A 持有）。
新到的长 prefill 要吃满池子时会把它们吃掉，B 真正被调度时 `num_cached_tokens` 掉到 0 → 整段重算
（或退化为 host tier 回读的 656 ms）。

## 实现（已落地）

`vllm/v1/core/kv_cache_manager.py`

| 成员 | 作用 |
|---|---|
| `pin_prefix_hit(request, blocks)` | `pool.touch()` 命中头部连续段，ref_cnt+1（块出 free 队列，不会被再分配/淘汰） |
| `release_waiter_pins(req_id)` | `pool.free_blocks(reversed(pinned))`，ref_cnt−1；被请求接手过的块回到 1，其余回 free 队列 |
| `release_all_waiter_pins()` | `reset_prefix_cache()` 前调用，否则 `num_used_blocks != 1` 会让重置失败 |
| `_waiter_pin_steps` + TTL | `new_step_starts()` 里推进计数，超 `WAITER_PIN_TTL_STEPS=256` 强制释放（兜底，防泄漏） |

调用点：

- `scheduler.py schedule()` 等待队列 `new_blocks is None` 的 break 处：`if self.running:` 才 pin。
  **池子空闲时 pin 没意义**——没有调度就不会有淘汰，而且此时 pin 反而会让 B 自己更晚被准入。
- `allocate_slots()` 两个返回点：请求接手块之后释放（此时块已被 `allocate_new_computed_blocks`
  `touch` 过，pin 若不再释放就是**永久泄漏一个引用**）。
- `Scheduler._free_request()`：abort/结束时释放。

## 三个关键修正（相对初版设计）

1. **不能只钉 16 块**。`find_longest_cache_hit` 从 block_hash[0] 开始扫，遇到第一个 miss 就停，
   所以只有"从头的连续前缀"值钱。钉住中间一段等于没钉。现在按剩余预算钉**头部连续段**，
   钉多少算多少（部分前缀 = 部分命中 = 按比例省重算）。
2. **pin 会让请求把自己锁死**。pin 掉的块不计入 `get_num_free_blocks()`，B 被钉 P 块后自己更
   难被准入。两道保护：`waiter_pin_floor = max(16, pool//64)`（永远给准入留地板）；
   `WAITER_PIN_MAX_FRACTION = 0.25`（最多钉 25%，保证 ≥75% 池子仍可分配，长 prefill 能继续
   累积 KV）。
3. **TTL 兜底**。任何漏掉的释放路径最多挂 256 步。

## 开关

- 环境变量 `VLLM_WAITER_PIN_BUDGET`（池子比例，0 = 关，上限 0.25）。
- 启动器：`start_qwen38_flash_next.ps1 -WaiterPinBudget 0.25`
  → `_dev/bin/_flashnext_struct_serve.ps1 -WaiterPinBudget`，只在 >0 时设环境变量。

## 验证

单测（`tests/v1/core/test_scheduler.py`，CPU，已通过）：

- `test_waiter_pin_keeps_queued_prefix_hit_alive[0-0]`：不 pin 时，一个吃满池子的冷 prefill 把
  共享前缀的第 1 块淘汰掉 → 命中 0。
- `...[0.25-31]`：同样压力下命中保持 31 块（496 tokens），且冷 prefill 仍吃掉其余全部块
  （`get_num_free_blocks() == 0`）。
- 两条都断言：请求被准入后 `num_waiter_pinned_blocks == 0`，全部释放后空闲块回到初始值（**无引用泄漏**）。
- `test_reset_prefix_cache_drops_waiter_pins`：有 pin 时 `reset_prefix_cache()` 仍能成功。

一个坑（踩过）：**冷 prefill 必须用不同 prompt**。同 prompt 的冷请求在 `allocate_slots` 末尾
会把相同前缀再缓存一遍，等待者从冷请求的新块上命中 → 两个臂都"通过"，其实没测到 pin。

## 端到端实测（2026-11-07，GPU2）

服务：`-Gpu 2 -Port 9402 -KvOffloadGb 0 -KvGiB 4 -MaxLen 90000 -WaiterPinBudget 0.25`
→ 池子 93,750 tokens / 55 块（block_size=1680），日志确认 `Waiter pin enabled: budget 25 blocks, floor 2`。

前置校验（本地前缀缓存确实在工作）：

| 请求 | prompt | cached | TTFT |
|---|---|---|---|
| 同一 prompt ×3 | 7,964 | 0 / 5,040 / 5,040 | 1,906/659/671 ms |
| base → 扩展 prompt | 14,888 / 24,793 | 0 / 11,760 | 3,172 / 2,693 ms |

并发场景（W 14,889 tokens 长解码；3 s 后 P0/P1 各 29,759；再 3 s 后 sharer = W 前缀
- 29,705 新 tokens）：

```
warm:     prompt=14889 cached=0     ttft= 3267 ms
sharer:   prompt=44594 cached=0     ttft=17666 ms   ← 完全没命中
GPU KV cache usage 55.6% → sharer 直接被准入
日志：没有任何 "Waiter pin ..." 行
```

**pin 一次都没触发。**

## 为什么触发不了（结论）

1. **pin 只在 `allocate_slots` 失败时取**。而一个查得到前缀缓存的请求只需要 1~2 个新块
   （`num_blocks_to_allocate` = 新增 token 的块数），所以只要池子里还有一点点空，它立刻被准入
   —— 根本不会排队，也就不会失败。
2. **等它真的失败时，前缀已经被吃掉了**。回收顺序是"最旧的先走"（`free_blocks` 把带 hash 的块
   追加到队尾），而被等待请求的前缀块正是最早被释放的那批 → 它们排在队首附近。所以"池子满到
   让它失败"和"它的前缀还在"这两件事基本互斥。
3. 极端情况下这两个条件能同时成立，只有一种形状：**前缀块正被一个还在跑的请求持有**（ref_cnt>0，
   不在 free 队列里）。这时 sharer 会失败、前缀也还活着，pin 才有东西可钉。这也是唯一值得保留的
   场景。

换句话说：当初的动机"B 在排队时前缀被淘汰"在这个引擎里几乎不成立——**杀死前缀的那次分配，
也正是能让 B 立刻准入的那次分配**。

## 建议（已执行：删除）

- 代码已回退，`git diff` 为空；启动器的 `-WaiterPinBudget` 也一并撤掉。
- 真要救这个场景，改法不是"失败时 pin"，而是**请求一进等待队列就 pin 它当时仍命中的部分**
  （在它被 `max_num_seqs` / token 预算挡住、根本没被检查的那些步里，前缀还在老化）。
  这是另一个设计，需要先量出"被非内存原因阻塞"的占比。
- 顺带查清了一件事（我一开始说错了）：**100K prefill 本身不崩**。同一份 ~99K 请求：

  | 配置 | 卡上剩余 | alloc-heal | 100K prefill TTFT |
  |---|---|---|---|
  | `-KvGiB 8` | 7.4 GiB | 0 次 | 19,969 ms |
  | `-KvGiB 16` | 1.1 GiB | 每秒触发（22 次） | 252,950 ms（12.7×） |

  崩溃（gather 下标越界 `vectorized gather kernel index out of bounds`，崩在 qwen4_exp 的
  PLE SSD prefetch）只出现过一次，就在 `-KvGiB 16`、`free=0MiB` 的那次；之后的同样配置跑通了。
  所以它是**低余量配置下的偶发**，不是"100K 的必然结果"。崩溃那次日志里只有 pin 的启用横幅，
  **没有任何一次 pin 被取**，与这个特性无关。

  真正可用的结论：64 GB 卡上 `-KvGiB 16`（权重 47.24 GiB + KV 16 GiB）把余量压到 1 GiB，
  alloc-heal 空转，100K prefill 慢一个数量级。留 ≥7 GiB 余量（`-KvGiB 8`）才是正常速度。

## 风险

- 收益窗口窄到实测为零（见上）；代价（钉住的块不能分配）却是真的。
- 与 4.1（写回）重叠：即使前缀被淘汰，多数也已进 host tier，损失是回读而不是重算。
- 不改变输出，只改变命中率与调度顺序。
