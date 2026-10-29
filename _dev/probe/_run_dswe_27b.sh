#!/usr/bin/env bash
# DeepSWE seed-0 ten-task subset against the local Qwen3.8-27B vLLM server,
# same protocol as the Maya arm (xhigh / 30000 / 200) and the same commit-aware
# host-side agent (deep_host_agent:CommitHostMiniSwe).
set -u
# harbor / pier are installed under ~/.local/bin, which a non-login WSL bash
# shell does not have on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd ~/deep-swe || exit 1

ids=()
for t in arcane-drift-detection-baselines bandit-structured-nosec-directives \
         dask-geospatial-pattern-fallbacks gitleaks-binary-bundle-extraction \
         hatch-git-dirty-worktree-detection helm-unknown-keys-fatal \
         jsonschema-deep-properties-dependency-failure \
         lookatme-http-detection-thresholds matplotlib-polar-antialiased-grid \
         python-config-path-discovery; do
    ids+=(-i "$t")
done
echo "tasks: ${#ids[@]}"

exec harbor run -p ./ \
    -c pier_ds_200.yaml \
    -a deep_host_agent:CommitHostMiniSwe \
    --agent.environment.env.VLLM_HOST "http://127.0.0.1:8000" \
    --agent.environment.env.TOKENIZER_PATH /work/vllm/tok \
    -n 2 --max-retries 2 --n-consecutive-successes-to-cancel 2 \
    -o jobs/dswe-27b --yes --quiet "${ids[@]}"
