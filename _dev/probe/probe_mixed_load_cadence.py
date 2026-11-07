# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-load probe: does a decode keep its cadence while a long prefill runs?

Streams one decode, waits, then fires a long prefill on another thread and
reports the decode's inter-token rate before, during and after the prefill.

Usage (service must already be up on ``ROOT``):
    .flashnext-root\\Scripts\\python.exe _dev/probe/probe_mixed_load_cadence.py 80000

``ignore_eos`` is required: a short answer would finish inside the 2 s warm-up
and read as "starved" instead of "done".
"""

import json
import statistics
import sys
import threading
import time
import urllib.request

ROOT = "http://127.0.0.1:9402"
MODEL = "Qwen3.8-Flash-Next"
CHARS_PER_TOKEN = 5.66
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer writes "
    "another paragraph about prefix caches, block tables and transfer queues. "
)


def build_prompt(tokens: int, tag: str) -> str:
    body = FILLER * (int(tokens * CHARS_PER_TOKEN / len(FILLER)) + 1)
    return (
        f"[{tag}] Read this and answer in one short sentence.\n{body}\n"
        "Question: name the animal."
    )


def stream(prompt: str, max_tokens: int, stamps: list[float] | None = None) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{ROOT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    usage: dict = {}
    t0 = time.perf_counter()
    ttft = None
    with urllib.request.urlopen(req, timeout=900) as resp:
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
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                if stamps is not None:
                    stamps.append(now)
    details = usage.get("prompt_tokens_details") or {}
    return {
        "ttft": ttft,
        "total": time.perf_counter() - t0,
        "prompt": usage.get("prompt_tokens"),
        "cached": details.get("cached_tokens", 0),
        "out": usage.get("completion_tokens"),
    }


def main() -> None:
    decode_stamps: list[float] = []
    prefill_box: dict[str, dict] = {}
    started: list[float] = []

    def run_decode() -> None:
        started.append(time.perf_counter())
        row = stream("Count slowly from one to a thousand.", 1200, decode_stamps)
        out = row["out"]
        total = row["total"]
        print(f"decode finished: out={out} total={total:.1f} s")

    def run_prefill() -> None:
        prompt = build_prompt(
            int(sys.argv[1]) if len(sys.argv) > 1 else 60000, f"p{time.time_ns()}"
        )
        prefill_box["row"] = stream(prompt, 8)

    dec = threading.Thread(target=run_decode, daemon=True)
    dec.start()
    time.sleep(2.0)
    pre = threading.Thread(target=run_prefill, daemon=True)
    pre.start()
    pre_start = time.perf_counter()
    pre.join()
    pre_end = time.perf_counter()
    dec.join()

    before = [s for s in decode_stamps if s < pre_start]
    during = [s for s in decode_stamps if pre_start <= s <= pre_end]
    after = [s for s in decode_stamps if s > pre_end]

    def rate(stamps: list[float]) -> str:
        if len(stamps) < 3:
            return f"n={len(stamps)} (too few)"
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        median_gap = statistics.median(gaps)
        return (
            f"{len(stamps)} tok, {1 / median_gap:.2f} tok/s "
            f"(median gap {median_gap * 1000:.0f} ms)"
        )

    row = prefill_box["row"]
    print(
        f"prefill: prompt={row['prompt']} ttft={row['ttft'] * 1000:.0f} ms "
        f"wall={pre_end - pre_start:.1f} s"
    )
    print(f"decode before prefill : {rate(before)}")
    print(f"decode during prefill : {rate(during)}")
    print(f"decode after prefill  : {rate(after)}")


if __name__ == "__main__":
    main()
