# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Port HyperQwen-CMP170hx's ``opt-170hx`` tuning of the split-KV verify kernel.

The kernel this project carries (``_dev/patches/wsl/spec-decode-attn.patch``,
picked up from syv-ai/HyperQwen at the 0.28 line) launches with

    warps = 8 if block_m >= 128 else 4
    tile  = 64 if (block_m <= 32 or D <= 128) else 32

which on this model is the worst of both: Qwen3.8-27B has 24 query heads over 4 KV
heads (G = 6) and DFlash2 drafts 7 tokens, so one request is 48 query rows ->
``block_m = 64`` -> **4 warps and a 32-token KV tile at D=256**. A [64, 256] fp32
accumulator is 128 registers a thread at 4 warps, so it spills, and the 32-token
tile walks the KV segment in twice as many steps as it needs to.

HyperQwen's CMP 170HX branch measured the shape that actually fits a GA100 and
shipped it as ``opt-170hx/``: 8 warps whenever D > 128, and a 64-token KV tile at
D=256 for ``block_m <= 64``, because a GA100 SM has 163 KB of shared memory where
sm86 has 99 KB and Turing 64 KB. Per-verify-step on their card, same checkpoint and
drafter: +6% at 32K, +9% at 64K, +19% at 128K, +25% at 192K, and ~13% at C4/C8 on
32K inputs; the 256/256 short protocol is neutral.

This script installs their kernel shape plus three additions of our own:

  * ``VLLM_SPEC_ATTN_TILE``   -- force the KV tile (0 = pick by geometry), which is
                                 what makes an A/B a restart instead of an edit;
  * ``VLLM_SPEC_ATTN_NSEG``   -- force the KV segment count (0 = the kernel's 16);
  * ``VLLM_SPEC_ATTN_DEBUG``  -- print the resolved launch geometry once a second.

It also halves the KV tile when Triton raises ``OutOfResources`` and remembers the
size that launched (HyperQwen's ``spec-attn-smem-fit``), so a card with less shared
memory than a GA100 degrades instead of failing.

Python only: no rebuild. Patch every package that will be loaded -- the installed
tree and, if a reinstall is likely, the source tree:

Usage:
    apply_spec_attn_170hx.py <.venv/Lib/site-packages/vllm> [<vllm> ...]
    apply_spec_attn_170hx.py --check <...>
    apply_spec_attn_170hx.py --revert <...>
"""

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "spec_attn_170hx" / "spec_decode_attn.py"
KERNEL_REL = Path("v1/attention/ops/spec_decode_attn.py")

_ATTN_KNOBS = (
    "VLLM_SPEC_ATTN_TILE",
    "VLLM_SPEC_ATTN_WARPS",
    "VLLM_SPEC_ATTN_NSEG",
)

DECL_ANCHOR = "    VLLM_SPEC_ATTN_BLOCK_M: int = 0\n"
# These constants are the exact bytes written into envs.py, where the registry
# entries run past 100 characters by house style. They are assembled from short
# pieces so this file stays inside the 88-column lint, without changing a byte of
# what lands in the installed package.
DECL_ADDITION = (
    "    # 170HX (GA100) tuning of the same kernel: KV tile override"
    " (0 = by geometry),\n"
    "    # KV segment override (0 = the kernel's 16) and a launch-geometry trace\n"
    + "".join(f"    {name}: int = 0\n" for name in _ATTN_KNOBS)
    + "    VLLM_SPEC_ATTN_DEBUG: bool = False\n"
)

REG_ANCHOR = (
    '    "VLLM_SPEC_ATTN_BLOCK_M": lambda: int('
    'os.environ.get("VLLM_SPEC_ATTN_BLOCK_M") or 0),\n'
)
REG_ADDITION = (
    "".join(
        f'    "{name}": lambda: int(os.environ.get("{name}") or 0),\n'
        for name in _ATTN_KNOBS
    )
    + '    "VLLM_SPEC_ATTN_DEBUG": lambda: '
    'os.environ.get("VLLM_SPEC_ATTN_DEBUG", "0") == "1",\n'
)


def _strip_knobs(text: str) -> str:
    """Remove whatever part of our addition is already there.

    The knobs grew after the first install (VLLM_SPEC_ATTN_WARPS came with the
    A/B), so a tree can hold an older, shorter copy. Strip every line we ever
    insert, then put the current block back once -- that is idempotent without
    duplicating keys.
    """
    ours = set(DECL_ADDITION.splitlines()) | set(REG_ADDITION.splitlines())
    ours.discard(DECL_ANCHOR.rstrip("\n"))
    ours.discard(REG_ANCHOR.rstrip("\n"))
    kept = []
    for line in text.splitlines(True):
        if line.rstrip("\n") not in ours:
            kept.append(line)
    return "".join(kept)


def _patch_envs(envs: Path, revert: bool, check: bool) -> str:
    text = envs.read_text(encoding="utf-8")
    complete = DECL_ADDITION in text and REG_ADDITION in text
    if check:
        return "knobs present" if complete else "knobs MISSING (or stale)"
    if revert:
        envs.write_text(_strip_knobs(text), encoding="utf-8")
        return "knobs removed"
    if complete:
        return "knobs already present"
    text = _strip_knobs(text)
    for anchor, addition, what in (
        (DECL_ANCHOR, DECL_ADDITION, "declaration"),
        (REG_ANCHOR, REG_ADDITION, "registration"),
    ):
        if anchor not in text:
            raise SystemExit(
                f"{envs}: anchor for the {what} not found -- re-diff this vLLM"
            )
        text = text.replace(anchor, anchor + addition, 1)
    envs.write_text(text, encoding="utf-8")
    return "knobs added"


def _patch_kernel(pkg: Path, revert: bool, check: bool) -> str:
    dst = pkg / KERNEL_REL
    if not dst.exists():
        raise SystemExit(
            f"{dst}: this stack has no split-KV verify kernel -- nothing to tune"
        )
    bak = dst.with_suffix(".py.orig")
    if check:
        if not bak.exists():
            return "kernel present, no .orig to compare against"
        tuned = dst.read_bytes() != bak.read_bytes()
        return "kernel TUNED" if tuned else "kernel STOCK"
    if revert:
        if not bak.exists():
            raise SystemExit(f"{bak}: no backup, cannot revert")
        shutil.copyfile(bak, dst)
        return "kernel reverted from .orig"
    if not bak.exists():
        shutil.copyfile(dst, bak)
    shutil.copyfile(SOURCE, dst)
    return "kernel installed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("packages", nargs="+", type=Path, help="vllm package directories")
    ap.add_argument("--check", action="store_true", help="report state, change nothing")
    ap.add_argument("--revert", action="store_true", help="restore the pre-patch files")
    args = ap.parse_args()
    for pkg in args.packages:
        pkg = pkg.resolve()
        envs = pkg / "envs.py"
        if not envs.exists():
            raise SystemExit(f"{envs}: not a vllm package directory")
        try:
            k = _patch_kernel(pkg, args.revert, args.check)
            e = _patch_envs(envs, args.revert, args.check)
        except SystemExit:
            raise
        print(f"{pkg}\n  kernel: {k}\n  envs:   {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
