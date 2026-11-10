# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Rewrite the spec_decode_attn.py section of the carried patch series.

`_dev/patches/spec_attn_170hx/spec_decode_attn.py` is the source of truth for the
tuned split-KV verify kernel; the patch file that `port_wsl_patches.py --site`
carries has to agree with it, or the boot-time step decides the installed file
was modified, reports `conflict`, and applies the old kernel over the new one.

Run this after every edit to the kernel, then confirm with:

    python _dev/patches/port_wsl_patches.py --site --check

The section is rebuilt from scratch (blob hash, line count and body), so the patch
always matches a file whose content hashes to what `git apply` expects.
"""

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATCH = REPO / "_dev/patches/wsl/spec-decode-attn.patch"
SOURCE = REPO / "_dev/patches/spec_attn_170hx/spec_decode_attn.py"
MARKER = (
    "diff --git a/v1/attention/ops/spec_decode_attn.py "
    "b/v1/attention/ops/spec_decode_attn.py"
)


def main() -> int:
    text = PATCH.read_text(encoding="utf-8", errors="replace")
    head, sep, _ = text.partition(MARKER)
    if not (head and sep):
        raise SystemExit(f"{PATCH} does not carry the {MARKER!r} anchor")
    # Normalize first: the pre-commit hooks on this checkout rewrite files with
    # CRLF, while the patch body (and the installed kernel) are LF. Hashing stdin
    # keeps the blob id independent of whatever the working copy uses.
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    lines = raw.decode("utf-8").splitlines()
    blob = (
        subprocess.run(
            ["git", "hash-object", "--stdin"], cwd=REPO, input=raw, capture_output=True
        )
        .stdout.decode()
        .strip()
    )
    if len(blob) != 40:
        raise SystemExit(f"git hash-object returned {blob!r}")
    section = (
        f"{MARKER}\n"
        "new file mode 100644\n"
        f"index 0000000..{blob[:7]}\n"
        "--- /dev/null\n"
        "+++ b/v1/attention/ops/spec_decode_attn.py\n"
        f"@@ -0,0 +1,{len(lines)} @@\n"
    )
    body = "".join(f"+{line}\n" for line in lines)
    PATCH.write_text(head + section + body, encoding="utf-8", newline="\n")
    print(f"rewrote {PATCH.name} -> {len(lines)} lines, blob {blob[:7]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
