# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generate deterministic long prompts for the step probe.

    python _dev/probe/_mk_long_prompt.py <out.txt> <target_tokens>

The text is synthetic but code-shaped with a nonce header, so a run never hits a
prefix cache warmed by an earlier one.
"""

import sys
import time

WORDS = [
    "result",
    "value",
    "buffer",
    "tensor",
    "stride",
    "offset",
    "length",
    "kernel",
    "block",
    "index",
    "mask",
    "scale",
    "decode",
    "prefill",
    "attention",
    "cache",
    "page",
    "slot",
    "batch",
    "request",
    "token",
    "layer",
    "head",
    "group",
    "compute",
    "launch",
    "stream",
    "event",
    "device",
    "memory",
    "shared",
    "global",
    "register",
    "warp",
    "thread",
    "return",
    "assert",
    "append",
    "extend",
    "update",
    "region",
    "mapping",
    "section",
    "handle",
    "allocate",
    "free",
]


def main() -> int:
    out = sys.argv[1]
    target = int(sys.argv[2])
    # ~1.3 tokens a word for this vocabulary; overshoot slightly and stop on size
    words = int(target / 1.28)
    nonce = f"nonce {time.time_ns()} {id(out)}"
    chunk = []
    for i in range(words):
        w = WORDS[(i * 7 + i // 11) % len(WORDS)]
        chunk.append(w)
        if i % 13 == 12:
            chunk.append(".")
        elif i % 7 == 6:
            chunk.append(",")
    text = nonce + " " + " ".join(chunk) + "\n"
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"{out}: {len(text)} chars, ~{words} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
