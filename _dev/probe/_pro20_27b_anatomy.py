# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""Per-trial anatomy for a Harbor Pro V2 job: reward, test counts, captured patch
size, agent time, step count, and any context-length error in the trial log.

Written because the eval side has two silent failure modes worth separating: a
patch that captured as 0 bytes (the agent committed by itself) and a trial that
died on the context ceiling rather than on the tests.
"""

import glob
import json
import os
from datetime import datetime

JOB = os.environ.get("PRO20_JOB", "/home/hong/SWE-bench_Pro-os/jobs/pro20-27b")


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def short_name(trial_dir):
    cfg = read_json(os.path.join(trial_dir, "config.json"))
    try:
        leaf = cfg["task"]["path"].split("/")[-1]
    except (TypeError, KeyError):
        return os.path.basename(trial_dir)
    return leaf.split("__", 1)[-1]


def seconds(block):
    if not block:
        return None
    start, end = block.get("started_at"), block.get("finished_at")
    if not start or not end:
        return None

    def stamp(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    return (stamp(end) - stamp(start)).total_seconds()


def test_counts(trial_dir):
    data = read_json(os.path.join(trial_dir, "verifier", "output.json"))
    if not data:
        return {}
    counts = {}
    for entry in data.get("tests") or []:
        status = entry.get("status") or "NONE"
        counts[status] = counts.get(status, 0) + 1
    return counts


def patch_bytes(trial_dir):
    names = ("model.patch",)
    roots = ("agent", "artifacts/logs/artifacts")
    for root in roots:
        for name in names:
            path = os.path.join(trial_dir, root, name)
            if os.path.exists(path) and os.path.getsize(path):
                return os.path.getsize(path)
    return 0


def step_count(trial_dir):
    path = os.path.join(trial_dir, "agent", "mini-swe-agent.trajectory.json")
    traj = read_json(path)
    if traj is None:
        return None
    msgs = traj.get("messages") if isinstance(traj, dict) else traj
    if not isinstance(msgs, list):
        return None
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    return roles.count("assistant")


def context_flag(trial_dir):
    path = os.path.join(trial_dir, "trial.log")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read().lower()
    needles = ("maximum context length", "context length", "reduce the number")
    hits = [needle for needle in needles if needle in text]
    if "error" in text:
        hits.append("error-in-log")
    return ",".join(hits)


def reward_of(trial_dir):
    path = os.path.join(trial_dir, "verifier", "reward.txt")
    if not os.path.exists(path):
        return "-"
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def main():
    columns = (
        "task",
        "reward",
        "P",
        "F",
        "SKIPPED",
        "total",
        "patch",
        "agent_s",
        "steps",
        "flags",
    )
    print("\t".join(columns))
    for trial in sorted(glob.glob(os.path.join(JOB, "*"))):
        if not os.path.isdir(trial):
            continue
        counts = test_counts(trial)
        result = read_json(os.path.join(trial, "result.json")) or {}
        agent = seconds(result.get("agent_execution"))
        steps = step_count(trial)
        row = [
            short_name(trial)[:40],
            reward_of(trial),
            str(counts.get("PASSED", 0)),
            str(counts.get("FAILED", 0)),
            str(counts.get("SKIPPED", 0)),
            str(sum(counts.values())),
            str(patch_bytes(trial)),
            str(round(agent)) if agent else "-",
            str(steps) if steps else "-",
            context_flag(trial),
        ]
        print("\t".join(row))


if __name__ == "__main__":
    main()
