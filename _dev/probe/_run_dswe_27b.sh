#!/usr/bin/env bash
# DeepSWE seed-0 ten-task subset against the local Qwen3.8-27B vLLM server,
# same protocol as the Maya arm (xhigh / 30000 / 200) and the same commit-aware
# host-side agent (deep_host_agent:CommitHostMiniSwe).
set -u
# harbor / pier are installed under ~/.local/bin, which a non-login WSL bash
# shell does not have on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd ~/deep-swe || exit 1

# The deterministic seed-0 ten tasks, i.e. the same set the DeepSeek
# (dswe-ds3), AutoRound (dswe-ar*) and Maya arms ran; running anything else
# makes the comparison meaningless. Listed in section 3.2 of
# agent_bench/RESULTS_pro_v2_deepswe_2026-10-23.md.
ids=()
for t in arcane-drift-detection-baselines bandit-structured-nosec-directives \
         effect-sse-httpapi-streaming go-critic-doc-link-checker \
         koota-entity-snapshot-rollback kysely-window-grouping-helpers \
         langchain-request-coalescing meriyah-explicit-resource-declarations \
         true-myth-iterable-collection-combinators vitest-duration-sharding; do
    ids+=(-i "$t")
done
echo "tasks: ${#ids[@]}"

exec harbor run -p tasks \
    -c pier_ds_200.yaml \
    -a deep_host_agent:CommitHostMiniSwe \
    --agent.environment.env.VLLM_HOST "http://127.0.0.1:8000" \
    --agent.environment.env.TOKENIZER_PATH /work/vllm/tok \
    -n 2 --max-retries 2 --n-consecutive-successes-to-cancel 2 \
    -o jobs/dswe-27b --yes --quiet "${ids[@]}"
