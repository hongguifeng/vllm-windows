# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""Cheap poll of a DeepSWE Harbor job: how many trials are done, which ones
resolved, and what died on an exception.

The job-level result.json is the only file that is rewritten while a job runs, so
this reads it and nothing else.
"""

import json
import os
import sys

JOB = os.environ.get("DSWE_JOB", "/home/hong/deep-swe/jobs/dswe-27b")


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    result = read_json(os.path.join(JOB, "result.json"))
    if result is None:
        print("no result.json yet")
        return 1
    stats = result["stats"]
    print(
        f"completed {stats['n_completed_trials']}/{result['n_total_trials']} "
        f"running {stats['n_running_trials']} "
        f"pending {stats['n_pending_trials']} "
        f"errored {stats['n_errored_trials']} "
        f"cancelled {stats['n_cancelled_trials']} "
        f"retries {stats['n_retries']}"
    )
    print(f"started {result['started_at']} finished {result['finished_at']}")
    for name, eval_block in (stats.get("evals") or {}).items():
        metrics = eval_block.get("metrics") or [{}]
        first = metrics[0]
        print(
            f"  {name}: trials {eval_block.get('n_trials')} "
            f"errors {eval_block.get('n_errors')} "
            f"f2p {first.get('f2p')} p2p {first.get('p2p')}"
        )
        rewards = (eval_block.get("reward_stats") or {}).get("reward", {})
        for value, trials in sorted(rewards.items()):
            print(f"    reward={value}: {', '.join(sorted(trials))}")
        for kind, trials in sorted((eval_block.get("exception_stats") or {}).items()):
            print(f"    {kind}: {', '.join(sorted(trials))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
