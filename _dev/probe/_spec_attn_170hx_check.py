# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Correctness check for the 170HX-tuned split-KV verify kernel.

Builds a paged GQA cache at the 27B geometry (24 query heads / 4 KV heads, D=256),
runs SpecDecodeAttention over a few requests with an 8-token verify block, and
compares against an fp32 torch reference for every KV-tile the launcher can pick.

    CUDA_VISIBLE_DEVICES=1 python _dev/probe/_spec_attn_170hx_check.py
"""

import os
import sys

import torch


def reference(
    q,
    key_cache,
    value_cache,
    cu_seqlens_q,
    seqused_k,
    block_table,
    num_reqs,
    scale,
    Hq,
    Hkv,
    D,
):
    out = torch.zeros_like(q, dtype=torch.float32)
    block_size = key_cache.shape[1]
    G = q.shape[1] // Hkv
    for req in range(num_reqs):
        q_start = int(cu_seqlens_q[req])
        q_len = int(cu_seqlens_q[req + 1]) - q_start
        kv_len = int(seqused_k[req])
        nblk = (kv_len + block_size - 1) // block_size
        blks = block_table[req, :nblk].to(torch.long)
        k = key_cache[blks].reshape(-1, Hkv, D)[:kv_len].float()
        v = value_cache[blks].reshape(-1, Hkv, D)[:kv_len].float()
        for i in range(q_len):
            pos = kv_len - q_len + i
            for kvh in range(Hkv):
                # all G query heads of this kv head at once
                qq = q[q_start + i, kvh * G : (kvh + 1) * G].float()  # [G, D]
                s = (qq @ k[: pos + 1, kvh].T) * scale  # [G, pos+1]
                p = torch.softmax(s, dim=-1)
                out[q_start + i, kvh * G : (kvh + 1) * G] = p @ v[: pos + 1, kvh]
    return out


def main():
    from vllm.v1.attention.ops.spec_decode_attn import SpecDecodeAttention

    torch.manual_seed(0)
    dev = "cuda"
    Hq, Hkv, D = 24, 4, 256
    block_size = 32
    num_reqs, qmax = 3, 8
    kv_lens = [4096, 12345, 20001]
    nblocks = sum((n + block_size - 1) // block_size for n in kv_lens) + 4
    scale = D**-0.5

    key = (
        torch.randn(nblocks, block_size, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.1
    )
    val = (
        torch.randn(nblocks, block_size, Hkv, D, dtype=torch.bfloat16, device=dev) * 0.1
    )
    bt = torch.zeros(num_reqs, nblocks, dtype=torch.int32, device=dev)
    nxt = 0
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device=dev)
    for i, n in enumerate(kv_lens):
        nb = (n + block_size - 1) // block_size
        bt[i, :nb] = torch.arange(nxt, nxt + nb, dtype=torch.int32, device=dev)
        nxt += nb
    cu = torch.tensor(
        [0] + [(i + 1) * qmax for i in range(num_reqs)], dtype=torch.int32, device=dev
    )
    q = torch.randn(num_reqs * qmax, Hq, D, dtype=torch.bfloat16, device=dev)
    qf = q.float()

    ref = reference(qf, key, val, cu, seqused, bt, num_reqs, scale, Hq, Hkv, D)

    att = SpecDecodeAttention(
        max_num_reqs=num_reqs,
        num_heads=Hq,
        head_dim=D,
        device=torch.device(dev),
        qmax=qmax,
    )
    rc = 0
    for tile in (32, 64):
        os.environ["VLLM_SPEC_ATTN_TILE"] = str(tile)
        # envs caches the value in a module-level registry; patch the attribute too
        import vllm.envs

        vllm.envs.VLLM_SPEC_ATTN_TILE = tile
        out = torch.zeros_like(q)
        att.run(q, key, val, out, cu, seqused, bt, scale, num_reqs, qmax)
        diff = (out.float() - ref).abs().max().item()
        print(
            f"tile={tile:3d}  max|ours - ref| = {diff:.5f}  "
            f"{'OK' if diff <= 0.02 else 'MISMATCH'}"
        )
        rc |= diff > 0.02
    del os.environ["VLLM_SPEC_ATTN_TILE"]
    return rc


if __name__ == "__main__":
    sys.exit(main())
