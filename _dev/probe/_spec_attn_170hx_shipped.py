# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""What the shipped kernel actually picks, across batch sizes and contexts.

No overrides: this reads `_plan`/`_auto_tile`/`_warps` exactly as the service runs
them, prints the resolved shape and the per-layer time, and puts the pre-2026-11-10
shape (32-token tile, 4 warps) beside it.

    CUDA_VISIBLE_DEVICES=2 python _dev/probe/_spec_attn_170hx_shipped.py
"""

import sys

import torch

HQ, HKV, D, BLOCK, QMAX = 24, 4, 256, 32, 8
SCALE = D**-0.5


def time_run(att, args, iters=40):
    for _ in range(8):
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
    orig_warps = sda.SpecDecodeAttention._warps

    def legacy_warps(self, block_m, d, ctas):
        return 4

    print(
        f"{'ctx':>7} {'C':>2} {'shipped shape':>26} {'shipped us':>10} "
        f"{'legacy us':>9} {'delta':>7}"
    )
    for kv_len in (32768, 131072):
        for c in (1, 2, 4, 8):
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
            block_m, qt, ntile = att._plan(QMAX, HQ // HKV, D)
            tile = vllm.envs.VLLM_SPEC_ATTN_TILE or sda._auto_tile(block_m, D)
            warps = att._warps(block_m, D, c * ntile * HKV * att._nseg())
            shipped = time_run(att, args)
            sda.SpecDecodeAttention._warps = legacy_warps
            vllm.envs.VLLM_SPEC_ATTN_TILE = 32
            legacy = time_run(att, args)
            sda.SpecDecodeAttention._warps = orig_warps
            vllm.envs.VLLM_SPEC_ATTN_TILE = 0
            shape = f"bm={block_m} tile={tile} warps={warps}"
            print(
                f"{kv_len:>7} {c:>2} {shape:>26} {shipped:>10.1f} {legacy:>9.1f} "
                f"{(legacy - shipped) / legacy * 100:>+6.1f}%"
            )
            del key, val, bt, cu, seqused, q, out, att
            torch.accelerator.empty_cache()
    sda.SpecDecodeAttention._plan = orig_plan
    return 0


if __name__ == "__main__":
    sys.exit(main())
