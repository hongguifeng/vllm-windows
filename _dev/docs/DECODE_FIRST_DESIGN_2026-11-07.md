# decode-first 按需预留（survey 4.3）—— 已删除，不采纳

**日期**：2026-11-07
**状态**：代码全部回退，工作树与 `1ab59d15df` 一致。留这份记录是为了别有人再试一遍。

## 它到底在解决什么（纠正 survey 的转述）

survey §4.3 写成"我们有粗粒度版本 `prefill_chunk_with_decodes`，它是精细版"，**不是**。
merlin 的 `vllm/merlin/decode_first.py`（174 行，`VLLM_MERLIN_DECODE_FIRST`）解决的是
**批内顺序饿死**：

`schedule()` 的 RUNNING 循环按 `self.running` 的准入顺序走，给每个请求
`min(wanted, token_budget)`。一条还在分块的 prefill 排在前面时先把预算吃光，排在**它后面**的
解码请求这一步就分到 0 个 token —— 直到那条 prefill 跑完才恢复。

他们的做法：先算每个合格解码者这一步真正要的 token（`num_tokens_with_spec + placeholders −
computed`，含 MTP/DFlash2 的 verify 行），prefill chunk 上限 =
`budget − 排在它后面的解码者之和`。分不清就放弃收紧（`kept_prefill`），绝不把 prefill 饿死。

## 我们实现过什么（已删除）

| 文件 | 内容 |
|---|---|
| `vllm/v1/core/sched/decode_first.py` | 新模块 122 行：`state()` / `reservations()` / `cap_prefill()` / 计数与 1000 步日志 |
| `vllm/v1/core/sched/scheduler.py` | `self.decode_first = state()`、循环前算 `decode_reserve`、`_reserve_prefill_lookahead` 之后收紧 chunk、`_shrink_prefill_chunk()` 重跑 Mamba 对齐 + lookahead 两道保护 |
| `vllm/envs.py` | `VLLM_DECODE_FIRST` |
| `tests/v1/core/test_scheduler.py` | 3 个测试（预留、跳过不合格解码者、永不把 chunk 压到 0），全套 180 passed |
| 启动器 | `-DecodeFirst` 透传 |

## 实测（knob 开，`-KvGiB 8 -MaxLen 262144`，GPU2 单卡）

79,225 token 冷 prefill（TTFT 16,857 ms）期间，另一条 `ignore_eos` 解码流：

| 时段 | 解码速度 | 相邻 token 间隔中位数 |
|---|---|---|
| prefill 之前 | 49.68 tok/s | 20 ms |
| prefill 期间 | **2.90 tok/s** | **345 ms** |
| prefill 之后 | 48.17 tok/s | 21 ms |

日志里 `Decode-first` 只有启动 banner 一行，计数行**一次都没出现** → knob 从未触发。

## 为什么按构造不可能触发

- `block_size: 1680`、`mamba_cache_mode: align`、`kv lcm block sizes 1680`
  → **prefill chunk 最小粒度 1680 token**，切不出更细的步。
- `max_num_batched_tokens: 2048`，一个 chunk 吃 1680，永远剩 368 ≥ 一个解码行的 token
  → 排在后面的解码**每一步都分得到**，间隔正好等于一个 step（345 ms），不是 2×/3× 倍。
  也就是说它从来没有被"跳过"，只是每步只发 1 个 token。
- 真把 chunk 压到 1680 以下，`_mamba_block_aligned_split` 会 round 到 0 → 走 `kept_prefill`
  → 放弃收紧。**这两个方向夹死了这个 knob**：能省下的预算不存在，能省下的量又不许省。

推论：这台机器上"prefill 期间解码 ≤ 1 token/step"是物理上限，**任何 token 预算层面的调度
knob 都改不了它**。掉速 17 倍的原因是每步时长（1680 token 的 chunk），不是分配。

## 真正有效的那条路（另一个改动，未做）

要提升 prefill 期间的解码速度，只能**整步让出**：每 N 个 prefill 步插一个纯解码步（时间片
轮转），解码拿到的就不是"1 token/步"，而是"每 N+1 步 1 个 token"。粗估 N=1 时解码可到
15~20 tok/s，代价是 prefill TTFT 涨 1.5~2 倍 —— **这是推算，没有测**。
survey 里 merlin 的 28% vs 10% 大概率来自这个机制（他们块小，能切细），不是 token 预留。

## 复用资产

- `_dev/probe/probe_mixed_load_cadence.py`（**保留并已提交**）：混载探针 —— 一条长解码 + 一条长 prefill 并发，
  报解码流在 prefill 前/中/后的 tok/s 与间隔中位数。做上面那个"整步让出"时直接拿来量。
  必须带 `ignore_eos`，否则短答模型 2 秒就 EOS，会把"答完了"误读成"被饿死"（踩过）。
- merlin 原码：`https://github.com/halt95/merlin-engine` 的 `vllm/merlin/decode_first.py`
  （不在 `vllm/v1/core/sched/` 下，当初按路径猜 404 了两次）。本地副本已删，需要再拉。

## 复现

```
& .\start_qwen38_flash_next.ps1 -Gpu 2 -Port 9402 -KvOffloadGb 0 -KvGiB 8 -MaxLen 262144 -DecodeFirst
& .flashnext-root\.venv\Scripts\python.exe _dev\probe\probe_mixed_load_cadence.py 80000
```
