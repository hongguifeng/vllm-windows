# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Which shape wins at which batch: the 2x2 of KV tile x warp count.

The 170HX tuning was measured on a single stream. This box also serves C4/C8
batches, and a verify step there starts more CTAs than the card has SMs, so the
tradeoff (one fat CTA per SM vs several lean ones) flips. This prints the whole
matrix so the default can be chosen from data instead of from a comment.

    CUDA_VISIBLE_DEVICES=2 python _dev/probe/_spec_attn_170hx_batch_matrix.py
"""

import sys

import torch

HQ, HKV, D, BLOCK, QMAX = 24, 4, 256, 32, 8
SCALE = D**-0.5
ARMS = ((4, 32, "t32w4"), (8, 32, "t32w8"), (4, 64, "t64w4"), (8, 64, "t64w8"))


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

    def plan4(self, q_len, g, d):
        block_m, qt, ntile, _ = orig_plan(self, q_len, g, d)
        return block_m, qt, ntile, 4

    def arm(warps, tile):
        sda.SpecDecodeAttention._plan = plan4 if warps == 4 else orig_plan
        vllm.envs.VLLM_SPEC_ATTN_TILE = tile

    heads = " ".join(f"{n:>8}" for _, _, n in ARMS)
    print(f"{'ctx':>7} {'C':>2} {heads}   best")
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
            res = []
            for warps, tile, _ in ARMS:
                arm(warps, tile)
                res.append(time_run(att, args))
            best = ARMS[min(range(len(res)), key=lambda i: res[i])][2]
            cells = " ".join(f"{v:>8.1f}" for v in res)
            print(f"{kv_len:>7} {c:>2} {cells}   {best}")
            del key, val, bt, cu, seqused, q, out, att
            torch.accelerator.empty_cache()
    sda.SpecDecodeAttention._plan = orig_plan
    vllm.envs.VLLM_SPEC_ATTN_TILE = 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
