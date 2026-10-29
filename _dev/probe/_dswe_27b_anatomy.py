# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""Per-trial anatomy for a Harbor DeepSWE job: reward, f2p/p2p counts, captured
patch size, agent time, step count, and how the trial ended.

DeepSWE reports fine-grained f2p/p2p inside the trial result rather than in a
verifier output file, and a trial can end without a patch at all, so this reads
`result.json` for the numbers and the artifact tree for the patch.
"""

import glob
import json
import os
from datetime import datetime

JOB = os.environ.get("DSWE_JOB", "/home/hong/deep-swe/jobs/dswe-27b")


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def short_name(trial_dir):
    result = read_json(os.path.join(trial_dir, "result.json"))
    if result:
        task = (result.get("task_id") or {}).get("path", "")
        if task:
            return task.split("/")[-1]
    return os.path.basename(trial_dir)


def agent_seconds(result):
    block = (result or {}).get("agent_execution") or {}
    start, end = block.get("started_at"), block.get("finished_at")
    if not start or not end:
        return None

    def stamp(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    return (stamp(end) - stamp(start)).total_seconds()


def rewards_of(result):
    verifier = (result or {}).get("verifier_result") or {}
    return verifier.get("rewards") or {}


def patch_bytes(trial_dir):
    for root in ("artifacts/logs/artifacts", "agent"):
        path = os.path.join(trial_dir, root, "model.patch")
        if os.path.exists(path) and os.path.getsize(path):
            return os.path.getsize(path)
    return 0


def step_count(trial_dir):
    traj = read_json(os.path.join(trial_dir, "agent", "mini-swe-agent.trajectory.json"))
    if traj is None:
        return None
    msgs = traj.get("messages") if isinstance(traj, dict) else traj
    if not isinstance(msgs, list):
        return None
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    return roles.count("assistant")


def end_flags(trial_dir, result):
    info = (result or {}).get("exception_info") or {}
    hits = [info["exception_type"]] if info.get("exception_type") else []
    path = os.path.join(trial_dir, "trial.log")
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read().lower()
        for needle in ("maximum context length", "context length", "step limit"):
            if needle in text:
                hits.append(needle.replace(" ", "-"))
    return ",".join(hits)


def main():
    columns = (
        "task",
        "reward",
        "f2p",
        "p2p",
        "patch",
        "agent_s",
        "steps",
        "out_tok",
        "flags",
    )
    print("\t".join(columns))
    for trial in sorted(glob.glob(os.path.join(JOB, "*"))):
        if not os.path.isdir(trial):
            continue
        result = read_json(os.path.join(trial, "result.json"))
        rew = rewards_of(result)
        agent = agent_seconds(result)
        out_tok = ((result or {}).get("agent_result") or {}).get("n_output_tokens")
        row = [
            short_name(trial)[:40],
            str(rew.get("reward", "-")),
            f"{rew.get('f2p_passed', '-')}/{rew.get('f2p_total', '-')}",
            f"{rew.get('p2p_passed', '-')}/{rew.get('p2p_total', '-')}",
            str(patch_bytes(trial)),
            str(round(agent)) if agent else "-",
            str(step_count(trial) or "-"),
            str(out_tok or "-"),
            end_flags(trial, result),
        ]
        print("\t".join(row))


if __name__ == "__main__":
    main()
