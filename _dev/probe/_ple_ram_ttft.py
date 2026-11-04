"""Long-prompt prefill comparison, which is where PLE row reads dominate."""

import json
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

OUT = Path(r"D:\code\vllm-windows\_dev\out\logs\ple_ram_ttft.txt")


def make_prompt(target_tokens=8000):
    """Build varied text so no prefix cache entry can be reused."""
    nonce = uuid.uuid4().hex[:8]
    sentences = [
        f"第{index}段：显存带宽决定了单位时间内能搬运多少权重，而容量只决定模型能不能放下。"
        for index in range(1, 900)
    ]
    body = "".join(sentences)
    # Roughly 1.4 characters per token for this text; trim to the target.
    return f"[{nonce}]\n" + body[: int(target_tokens * 1.4)]


def post(port, payload, timeout=1800):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def counter(port, name):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        text = r.read().decode()
    total = count = 0.0
    for line in text.splitlines():
        if line.startswith(f"{name}_sum"):
            total += float(line.rsplit(" ", 1)[1])
        elif line.startswith(f"{name}_count"):
            count += float(line.rsplit(" ", 1)[1])
    return total, count


rows = []
ports = (9393, 9394)
samples = {port: [] for port in ports}
prompt_tokens = 0

for round_index in range(3):
    for port in ports:
        prompt = make_prompt()
        before = counter(port, "vllm:time_to_first_token_seconds")
        start = time.perf_counter()
        data = post(
            port,
            {
                "model": "Qwen3.8-Flash-Next",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 16,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        wall = time.perf_counter() - start
        after = counter(port, "vllm:time_to_first_token_seconds")
        prompt_tokens = data["usage"]["prompt_tokens"]
        ttft = (after[0] - before[0]) / max(after[1] - before[1], 1) * 1e3
        samples[port].append(ttft)
        rows.append(f"round {round_index} port {port}: {prompt_tokens} prompt tokens, TTFT {ttft:.0f} ms (wall {wall*1e3:.0f} ms)")

for port in ports:
    rows.append(f"port {port}: median TTFT {statistics.median(samples[port]):.0f} ms over {len(samples[port])} runs")
rows.append("")
rows.append("prompt tokens per request: %d" % prompt_tokens)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(rows), encoding="utf-8")
print("\n".join(rows))
