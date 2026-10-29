# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""List the tests a Harbor trial failed, so a failure can be named rather than
counted. Near-miss and over-reach look identical as "reward=0" otherwise."""

import glob
import json
import os

JOB = os.environ.get("PRO20_JOB", "/home/hong/SWE-bench_Pro-os/jobs/pro20-27b")


def main():
    for trial in sorted(glob.glob(os.path.join(JOB, "*"))):
        if not os.path.isdir(trial):
            continue
        reward_path = os.path.join(trial, "verifier", "reward.txt")
        if not os.path.exists(reward_path):
            continue
        with open(reward_path, encoding="utf-8") as fh:
            if fh.read().strip() == "1":
                continue
        out_path = os.path.join(trial, "verifier", "output.json")
        if not os.path.exists(out_path):
            continue
        with open(out_path, encoding="utf-8") as fh:
            entries = json.load(fh).get("tests") or []
        print(os.path.basename(trial))
        for entry in entries:
            if entry.get("status") == "FAILED":
                print(f"   {entry.get('name')}")


if __name__ == "__main__":
    main()
