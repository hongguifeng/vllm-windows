# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""One-line progress read for the pro20-27b harbor job.

Prints finished/resolved counts, the failures with their agent time, and which
trials are still in flight, so a poll costs a few lines instead of a whole table.
"""

import glob
import json
import os
from datetime import datetime

JOB = "/home/hong/SWE-bench_Pro-os/jobs/pro20-27b"


def short_name(trial_dir):
    cfg_path = os.path.join(trial_dir, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg["task"]["path"].split("/")[-1].split("__", 1)[-1][:40]
    except Exception:
        return os.path.basename(trial_dir)[:40]


def seconds(block):
    if not block:
        return None
    start, end = block.get("started_at"), block.get("finished_at")
    if not start or not end:
        return None
    stamp = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (stamp(end) - stamp(start)).total_seconds()


def main():
    done, running, failed = [], [], []
    for trial in sorted(glob.glob(os.path.join(JOB, "*"))):
        if not os.path.isdir(trial):
            continue
        name = short_name(trial)
        result_path = os.path.join(trial, "result.json")
        if not os.path.exists(result_path):
            running.append(name)
            continue
        reward_path = os.path.join(trial, "verifier", "reward.txt")
        reward = None
        if os.path.exists(reward_path):
            with open(reward_path, encoding="utf-8") as fh:
                reward = fh.read().strip()
        with open(result_path, encoding="utf-8") as fh:
            agent = seconds(json.load(fh).get("agent_execution"))
        done.append((name, reward, agent))
        if reward != "1":
            failed.append((name, reward, agent))
    resolved = sum(1 for _, r, _ in done if r == "1")
    print(f"done={len(done)} resolved={resolved} running={len(running)}")
    for name, reward, agent in failed:
        secs = f"{round(agent)}s" if agent else "-"
        print(f"  FAIL {name} reward={reward} agent={secs}")
    for name in running:
        print(f"  RUN  {name}")


if __name__ == "__main__":
    main()
