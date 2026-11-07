# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Quantify how much KV the tier spills to disk for a long prompt."""

import json
import time
import urllib.request
from pathlib import Path

PORT = 9394
OUT = Path(r"D:\code\vllm-windows\_dev\out\logs\ple_ram_spill.txt")


def metric(name, transfer):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30) as r:
        text = r.read().decode()
    wanted = f'transfer_type="{transfer}"'
    for line in text.splitlines():
        if not line.startswith(f"{name}{{") or wanted not in line:
            continue
        try:
            return float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            return 0.0
    return 0.0


def generate(prompt):
    body = json.dumps(
        {
            "model": "Qwen3.8-Flash-Next",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        data = json.loads(response.read())
    return data["usage"]["prompt_tokens"], time.perf_counter() - start


nonce = str(time.time())
text = "".join(
    f"第{index}段，显存带宽决定搬运速度，容量只决定能否放下。"
    for index in range(1, 4000)
)
prompt = f"[{nonce}]\n" + text[: 30000 * 14 // 10]

before_out = metric("vllm:kv_offload_total_bytes_total", "GPU_to_CPU")
before_in = metric("vllm:kv_offload_total_bytes_total", "CPU_to_GPU")
tokens, wall = generate(prompt)
after_out = metric("vllm:kv_offload_total_bytes_total", "GPU_to_CPU")
after_in = metric("vllm:kv_offload_total_bytes_total", "CPU_to_GPU")

spilled = after_out - before_out
restored = after_in - before_in
lines = [
    f"prompt tokens: {tokens}",
    f"wall: {wall:.1f} s",
    f"KV spilled GPU->CPU: {spilled / 1e6:.1f} MB",
    f"KV restored CPU->GPU: {restored / 1e6:.1f} MB",
    f"per token: {spilled / tokens / 1e3:.1f} KB/token" if tokens else "",
    f"projection at 100k tokens: {spilled / tokens * 100_000 / 1e9:.2f} GB"
    if tokens
    else "",
]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
