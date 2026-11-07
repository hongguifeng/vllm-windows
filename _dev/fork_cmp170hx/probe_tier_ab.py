# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""KV host-tier A/B probe: what the tier costs and what it restores.

Two modes, both against a running Flash-Next service. Stdlib only, so any
interpreter can run it.

  prefill   repeat a fixed long prompt and report TTFT. Same prompt string in
            every arm means identical token counts, so arms differ only by tier
            configuration. This is the "tax" measurement.
  evict     session A prefill, a pressure request large enough to push A's
            blocks off the card, then A again. The second A turn reports
            cached_tokens and TTFT: with the tier off it re-prefills, with the
            tier on it should restore. This is the "benefit" measurement.

Transfer counters are scraped from /metrics before and after each phase
(vllm:kv_offload_store_bytes is the GPU->host write volume, load_bytes the
host->GPU restore volume).

Usage:
    .flashnext-root\\.venv\\Scripts\\python.exe _dev\\fork_cmp170hx\\probe_tier_ab.py \
        --root http://127.0.0.1:9402 --mode prefill --reps 3
    ... --mode evict --prefix-tokens 40000 --pressure-tokens 70000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time
import urllib.request

# Rough chars per token for the filler sentence below; the actual count is read
# back from usage.prompt_tokens of every request and printed, so a miss here
# only moves the label, never the comparison. Calibrated on Flash-Next: a 4.4
# estimate produced 5368 tokens for a 6900-token target (5.66 chars/token).
CHARS_PER_TOKEN = 5.66
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer writes "
    "another paragraph about prefix caches, block tables and transfer queues. "
)


def build_prompt(tokens: int, tag: str) -> str:
    body = FILLER * max(1, int(tokens * CHARS_PER_TOKEN / len(FILLER)) + 1)
    question = "Question: name the animal in the first sentence."
    return (
        f"[{tag}] Read the following material and answer in one short sentence."
        f"\n{body}\n{question}"
    )


def post(root: str, payload: dict, timeout: float = 900.0):
    req = urllib.request.Request(
        f"{root}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def stream_chat(root: str, model: str, prompt: str, max_tokens: int) -> dict:
    """Stream one chat completion; return TTFT, usage and the text."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    text: list[str] = []
    usage: dict = {}
    with post(root, payload) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("reasoning_content") or delta.get("content")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(piece)
    total = time.perf_counter() - t0
    details = usage.get("prompt_tokens_details") or {}
    return {
        "ttft_s": ttft,
        "total_s": total,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens", 0),
        "out_tokens": usage.get("completion_tokens"),
        "text": "".join(text)[:80],
    }


def get_model(root: str) -> str:
    with urllib.request.urlopen(f"{root}/v1/models", timeout=30) as r:
        data = json.loads(r.read().decode())
    return data["data"][0]["id"]


COUNTERS = (
    "vllm:kv_offload_store_bytes_total",
    "vllm:kv_offload_load_bytes_total",
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
)


def get_metrics(root: str) -> dict:
    out = dict.fromkeys(COUNTERS, 0.0)
    try:
        with urllib.request.urlopen(f"{root}/metrics", timeout=30) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as exc:  # metrics are optional for the probe
        print(f"  (metrics unavailable: {exc})")
        return out
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, value = line.rsplit(" ", 1)
        base = name.split("{", 1)[0]
        if base in out:
            with contextlib.suppress(ValueError):
                out[base] += float(value)
    return out


def fmt(row: dict) -> str:
    """One result row on one line."""
    if row["ttft_s"] is None:
        return f"prompt={row['prompt_tokens']} no tokens"
    return (
        f"prompt={row['prompt_tokens']} cached={row['cached_tokens']} "
        f"ttft={row['ttft_s'] * 1000:.0f} ms"
    )


def mib(n: float) -> str:
    return f"{n / (1024 * 1024):.1f} MiB"


def run_prefill(args, model: str) -> list[dict]:
    """Repeat one fixed prompt per size, which is the tier's tax measurement."""
    rows = []
    for size in (int(s) for s in args.sizes.split(",") if s.strip()):
        prompt = build_prompt(size, f"size{size}")
        print(f"  size {size}:")
        for rep in range(args.reps):
            row = stream_chat(args.root, model, prompt, args.max_tokens)
            rows.append(row)
            print(f"    rep{rep}: {fmt(row)}")
            time.sleep(args.gap)
        ttfts = [r["ttft_s"] * 1000 for r in rows[-args.reps :] if r["ttft_s"]]
        if ttfts:
            print(f"    median ttft {statistics.median(ttfts):.0f} ms")
    return rows


def run_evict(args, model: str) -> list[dict]:
    """A1 -> pressure -> A2, which is the only sequence that can show a restore."""
    rows = []
    a_prompt = build_prompt(args.prefix_tokens, "sessionA")
    follow = a_prompt + "\nFollow-up: which animal was it again?"

    before = get_metrics(args.root)
    print("  A1 (cold):")
    a1 = stream_chat(args.root, model, a_prompt, args.max_tokens)
    rows.append(a1)
    print(f"    {fmt(a1)}")
    time.sleep(args.flush_s)

    print("  pressure (should push A off the card):")
    for i in range(args.pressure_reps):
        prompt = build_prompt(args.pressure_tokens, f"pressure{i}-{time.time_ns()}")
        pr = stream_chat(args.root, model, prompt, args.max_tokens)
        rows.append(pr)
        print(f"    P{i}: {fmt(pr)}")
        time.sleep(args.flush_s)

    print("  A2 (follow-up, the restore):")
    a2 = stream_chat(args.root, model, follow, args.max_tokens)
    rows.append(a2)
    print(f"    {fmt(a2)}")

    after = get_metrics(args.root)
    delta = {k: after[k] - before[k] for k in COUNTERS}
    print(
        f"  counters: store +{mib(delta['vllm:kv_offload_store_bytes_total'])}, "
        f"load +{mib(delta['vllm:kv_offload_load_bytes_total'])}, "
        f"prefix queries +{delta['vllm:prefix_cache_queries']:.0f}, "
        f"hits +{delta['vllm:prefix_cache_hits']:.0f}"
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="http://127.0.0.1:9402")
    ap.add_argument("--mode", choices=("prefill", "evict"), default="prefill")
    ap.add_argument("--sizes", default="6900,29700")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--prefix-tokens", type=int, default=40000)
    ap.add_argument("--pressure-tokens", type=int, default=70000)
    ap.add_argument("--pressure-reps", type=int, default=2)
    ap.add_argument("--flush-s", type=float, default=4.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = get_model(args.root)
    print(f"root={args.root} model={model} mode={args.mode}")
    m0 = get_metrics(args.root)
    print(f"start counters: {m0}")

    rows = (
        run_prefill(args, model) if args.mode == "prefill" else run_evict(args, model)
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args), "rows": rows}, fh, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
