# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Context sweep for the verify attention, legacy shape vs the 170HX shape.

Legacy is what this repo shipped before 2026-11-10 (32-token KV tile, 4 warps at
D=256); tuned is what `_dev/patches/spec_attn_170hx/` installs (64-token tile, 8
warps). Geometry is the 27B's: 24 query heads / 4 KV heads (G=6), head_dim 256,
8 verify rows per request (DFlash2 drafts 7).

    CUDA_VISIBLE_DEVICES=2 python _dev/probe/_spec_attn_170hx_sweep.py
"""

import sys

import torch

HQ, HKV, D, BLOCK, QMAX = 24, 4, 256, 32, 8
SCALE = D**-0.5
CONTEXTS = (4096, 16384, 32768, 65536, 131072)
BATCHES = (1, 4)


def time_run(att, args, iters=50):
    for _ in range(10):
        att.run(*args)
    torch.accelerator.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        att.run(*args)
    end.record()
    torch.accelerator.synchronize()
    return start.elapsed_time(end) / iters * 1e3


def main():
    import vllm.envs
    from vllm.v1.attention.ops import spec_decode_attn as sda

    torch.manual_seed(0)
    dev = torch.device("cuda")
    orig_plan = sda.SpecDecodeAttention._plan

    def plan4(self, q_len, g, d):
        block_m, qt, ntile, _ = orig_plan(self, q_len, g, d)
        return block_m, qt, ntile, 4

    def arm(warps, tile):
        sda.SpecDecodeAttention._plan = plan4 if warps == 4 else orig_plan
        vllm.envs.VLLM_SPEC_ATTN_TILE = tile

    print(f"{'ctx':>7} {'C':>2} {'legacy us':>10} {'tuned us':>9} {'delta':>7}")
    for kv_len in CONTEXTS:
        for c in BATCHES:
            nb = (kv_len + BLOCK - 1) // BLOCK
            key = (
                torch.randn(c * nb, BLOCK, HKV, D, dtype=torch.bfloat16, device=dev)
                * 0.1
            )
            val = torch.randn_like(key) * 0.1
            bt = torch.arange(c * nb, dtype=torch.int32, device=dev).reshape(c, nb)
            cu = torch.tensor(
                [i * QMAX for i in range(c + 1)], dtype=torch.int32, device=dev
            )
            seqused = torch.full((c,), kv_len, dtype=torch.int32, device=dev)
            q = torch.randn(c * QMAX, HQ, D, dtype=torch.bfloat16, device=dev) * 0.1
            out = torch.zeros_like(q)
            att = sda.SpecDecodeAttention(
                max_num_reqs=c, num_heads=HQ, head_dim=D, device=dev, qmax=QMAX
            )
            args = (q, key, val, out, cu, seqused, bt, SCALE, c, QMAX)
            arm(4, 32)
            legacy = time_run(att, args)
            arm(8, 64)
            tuned = time_run(att, args)
            print(
                f"{kv_len:>7} {c:>2} {legacy:>10.1f} {tuned:>9.1f} "
                f"{(legacy - tuned) / legacy * 100:>+6.1f}%"
            )
            del key, val, bt, cu, seqused, q, out, att
            torch.accelerator.empty_cache()
    sda.SpecDecodeAttention._plan = orig_plan
    vllm.envs.VLLM_SPEC_ATTN_TILE = 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
