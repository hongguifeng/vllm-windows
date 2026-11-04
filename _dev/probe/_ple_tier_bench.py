"""Measure prefill and decode with the KV tier on or off (same port, same GPU)."""

import json
import statistics
import sys
import time
import urllib.request
import uuid

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9394
LABEL = sys.argv[2] if len(sys.argv) > 2 else "tier"


def post(payload, timeout=1800):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read())
    return data, time.perf_counter() - start


def counter(base):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30) as r:
        text = r.read().decode()
    total = count = 0.0
    for line in text.splitlines():
        if line.startswith(f"{base}_sum"):
            total += float(line.rsplit(" ", 1)[1])
        elif line.startswith(f"{base}_count"):
            count += float(line.rsplit(" ", 1)[1])
    return total, count


def make_prompt(target_tokens):
    nonce = uuid.uuid4().hex[:8]
    text = "".join(
        f"第{index}段，显存带宽决定搬运速度，容量只决定能否放下。"
        for index in range(1, 6000)
    )
    return f"[{nonce}]\n" + text[: int(target_tokens * 1.4)]


def prefill(target_tokens):
    before = counter("vllm:time_to_first_token_seconds")
    data, wall = post(
        {
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": make_prompt(target_tokens)}],
            "max_tokens": 16,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    after = counter("vllm:time_to_first_token_seconds")
    ttft = (after[0] - before[0]) / max(after[1] - before[1], 1) * 1e3
    return data["usage"]["prompt_tokens"], ttft, wall * 1e3


def decode():
    before = counter("vllm:inter_token_latency_seconds")
    data, _ = post(
        {
            "model": "Qwen3.8-Flash-Next",
            "messages": [
                {
                    "role": "user",
                    "content": "用三句话解释为什么显存带宽比容量更影响大模型解码速度。",
                }
            ],
            "max_tokens": 192,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    after = counter("vllm:inter_token_latency_seconds")
    steps = after[1] - before[1]
    itl = (after[0] - before[0]) / max(steps, 1) * 1e3
    return data["usage"]["completion_tokens"], itl, steps


rows = [f"=== {LABEL} (port {PORT}) ==="]
for size in (7000, 30000):
    samples = [prefill(size) for _ in range(3)]
    tokens = samples[0][0]
    ttft = statistics.median(s[1] for s in samples)
    wall = statistics.median(s[2] for s in samples)
    rows.append(
        f"prefill {tokens:>6} tokens: TTFT {ttft:7.0f} ms  wall {wall:7.0f} ms  "
        f"runs {[round(s[1]) for s in samples]}"
    )

completions = [decode() for _ in range(3)]
rows.append(
    f"decode 192 tokens: ITL {statistics.median(c[1] for c in completions):5.2f} ms  "
    f"steps {[round(c[2]) for c in completions]}  "
    f"tokens {[c[0] for c in completions]}"
)
spill = counter("vllm:kv_offload_total_bytes_total")
rows.append(f"kv_offload bytes total: {spill[0] / 1e9:.2f} GB (sample count {spill[1]:.0f})")
print("\n".join(rows))
