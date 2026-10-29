# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""Clone the xhigh/30000/200 agent config for a local endpoint, raising the
per-request timeout. litellm's 600 s default truncates a long generation while
two trials share one card (the Maya arm hit exactly this)."""

import sys

import yaml

src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as fh:
    data = yaml.safe_load(fh)
data["model"]["model_kwargs"]["timeout"] = 3600
with open(dst, "w", encoding="utf-8") as fh:
    fh.write(yaml.safe_dump(data, sort_keys=False))
print("wrote", dst)
