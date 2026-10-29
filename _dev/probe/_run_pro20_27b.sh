#!/usr/bin/env bash
# SWE-Bench Pro V2 subset, 20 tasks, against the local Qwen3.8-27B vLLM server
# on Windows (host network from WSL). Same harness as the Maya arm
# (host_mini_swe:HostMiniSweAgent) and the same protocol
# (xhigh / 30000 tokens / 200 steps). 2 concurrent trials; DFlash2 absorbs the
# decode load, the server is single-card.
set -u
# harbor / pier are installed under ~/.local/bin, which a non-login WSL bash
# shell does not have on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd ~/SWE-bench_Pro-os || exit 1

ids=()
for d in datasets/pro20/instance_*; do
    ids+=(-i "$(basename "$d")")
done
echo "tasks: ${#ids[@]}"

exec harbor run -p datasets/pro20 \
    -c v2/tooling/configs/host_xhigh_200_27b.yaml \
    --agent.environment.env.VLLM_HOST "http://127.0.0.1:8000" \
    --agent.environment.env.TOKENIZER_PATH /work/vllm/tok \
    -n 2 --max-retries 2 --n-consecutive-successes-to-cancel 2 \
    -o jobs/pro20-27b --yes --quiet "${ids[@]}"
