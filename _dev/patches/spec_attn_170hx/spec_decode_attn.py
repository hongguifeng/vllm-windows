# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Split-KV paged attention for speculative-decode batches (a few query tokens per
request, GQA), Triton.

Neither vLLM's FlashAttention-2 path nor its Triton unified attention split the KV
sequence across SMs when a request has more than one query token: with MTP k=4
(5 queries) on a 24-head model that leaves 24 (FA) or ~8 (Triton) thread blocks on an
82-SM RTX 3090 and the attention layer takes ~57 us for a 1.5k-token context.
This kernel gives every (request, kv-head, query tile) NUM_SEGMENTS blocks, each
computing an online-softmax partial over its slice of the KV cache for all its query
rows at once (G = query heads per kv head), followed by a tiny combine kernel.

Long blocks: the query rows of one request (q_len x G of them) are split into tiles of
BLOCK_M rows, so the kernel is not capped at BLOCK_M // G query tokens. That cap is what
made lookup-augmented drafting unaffordable past a block of 7 -- a 16-token verify fell
back to FA2 and doubled the step at 25k context. Each tile re-reads the KV segment, so
BLOCK_M is chosen to keep the tile count at 1 where the register budget allows.

170HX tuning (2026-11-10, from aiultrayang/HyperQwen-CMP170hx opt-170hx): the KV tile
is 64 tokens at D=256 for the production 8-query shape -- GA100 allows 163 KB of
shared memory per block, not sm86's 99 KB -- and D>128 uses 8 warps, because a
[BLOCK_M, D] fp32 accumulator does not fit 4 warps at D=256. A tile that still does
not launch is halved and the size that did is remembered. VLLM_SPEC_ATTN_TILE and
VLLM_SPEC_ATTN_NSEG override the tile and the KV segment count for A/B work;
VLLM_SPEC_ATTN_DEBUG prints the resolved launch geometry once per second.

Layout matches vLLM's FLASH_ATTN backend: q [T, Hq, D], key/value cache
[num_blocks, block_size, Hkv, D] (block_size any multiple of 16), block_table
[num_reqs, max_blocks], seqused_k [num_reqs] = kv length including the new tokens,
cu_seqlens_q [num_reqs + 1]. Query token i of a request sits at kv position
seqused_k - q_len + i and attends causally.

Restrictions: q_len <= QMAX_TOKENS per request, D a power of two <= 256, no sliding
window / softcap / alibi.
"""

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton

try:
    from triton.runtime.errors import OutOfResources
except ImportError:  # Triton without the typed error: nothing to catch
    OutOfResources = ()

NUM_SEGMENTS = 16
BLOCK_M = 64  # query rows (q_len * G) per program at the default register budget
BLOCK_M_BIG = 128  # ... and with 8 warps, which keeps a 16-token block in one tile
QMAX_TOKENS = 64  # query tokens per request the caller may ask for

# KV tile that actually launched, keyed by (device, block_m, D, kv dtype). Only
# written when a launch raised OutOfResources, so the retry cost is paid once.
_TILE_FITS = {}


@triton.jit
def _spec_attn_partial(
    q_ptr,
    k_ptr,
    v_ptr,
    bt_ptr,
    seqused_ptr,
    cu_q_ptr,
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_bt,
    G: tl.constexpr,
    Hq: tl.constexpr,
    QMAX: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE: tl.constexpr,
    NSEG: tl.constexpr,
    QT: tl.constexpr,
    NTILE: tl.constexpr,
):
    pid = tl.program_id(0)
    req = pid // NTILE
    qtile = pid % NTILE
    kvh = tl.program_id(1)
    seg = tl.program_id(2)

    q_start = tl.load(cu_q_ptr + req)
    q_len = tl.load(cu_q_ptr + req + 1) - q_start
    kv_len = tl.load(seqused_ptr + req)

    # rows: r = i * G + g  -> query token qtile * QT + i (0..q_len-1), head kvh*G + g
    r = tl.arange(0, BLOCK_M)
    ri = qtile * QT + r // G
    rg = r % G
    row_ok = (r < QT * G) & (ri < q_len)
    q_pos = kv_len - q_len + ri  # kv position of each query row
    d = tl.arange(0, D)
    q_ptrs = (
        q_ptr
        + (q_start + ri)[:, None] * stride_qt
        + (kvh * G + rg)[:, None] * stride_qh
        + d[None, :]
    )
    q = tl.load(q_ptrs, mask=row_ok[:, None], other=0.0)

    # this segment's key range
    tiles_total = (kv_len + TILE - 1) // TILE
    tiles_per_seg = (tiles_total + NSEG - 1) // NSEG
    t0 = seg * tiles_per_seg
    t1 = tl.minimum(t0 + tiles_per_seg, tiles_total)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    qs = (q * scale).to(tl.bfloat16)

    for t in range(t0, t1):
        pos = t * TILE + tl.arange(0, TILE)
        k_ok = pos < kv_len
        blk = tl.load(bt_ptr + req * stride_bt + pos // BLOCK_SIZE, mask=k_ok, other=0)
        # int64: blk * stride_kb (and the int8 scale strides) overflow int32 for
        # large KV pool (issue #86: a 480k-token pool on a 64 GB card).
        blk = blk.to(tl.int64)
        slot = pos % BLOCK_SIZE
        k_ptrs = (
            k_ptr
            + blk[:, None] * stride_kb
            + slot[:, None] * stride_ks
            + kvh * stride_kh
            + d[None, :]
        )
        v_ptrs = (
            v_ptr
            + blk[:, None] * stride_vb
            + slot[:, None] * stride_vs
            + kvh * stride_vh
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=k_ok[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_ok[:, None], other=0.0)
        s = tl.dot(qs, tl.trans(k)).to(tl.float32)  # [BLOCK_M, TILE]
        allowed = k_ok[None, :] & (pos[None, :] <= q_pos[:, None]) & row_ok[:, None]
        s = tl.where(allowed, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(tl.where(m_i == float("-inf"), float("-inf"), m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m_i = m_new

    # store partials at flat index ((req*Hq + head)*QMAX + i)*NSEG + seg
    hrow = kvh * G + rg
    pidx = ((req * Hq + hrow) * QMAX + ri) * NSEG + seg
    tl.store(part_o_ptr + pidx[:, None] * D + d[None, :], acc, mask=row_ok[:, None])
    tl.store(part_m_ptr + pidx, m_i, mask=row_ok)
    tl.store(part_l_ptr + pidx, l_i, mask=row_ok)


@triton.jit
def _spec_attn_combine(
    part_o_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    cu_q_ptr,
    stride_o,
    stride_oh,
    Hq: tl.constexpr,
    QMAX: tl.constexpr,
    D: tl.constexpr,
    NSEG: tl.constexpr,
):
    req = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.program_id(2)
    q_start = tl.load(cu_q_ptr + req)
    q_len = tl.load(cu_q_ptr + req + 1) - q_start
    if i < q_len:
        base = ((req * Hq + h) * QMAX + i) * NSEG
        segs = tl.arange(0, NSEG)
        m = tl.load(part_m_ptr + base + segs)
        seg_l = tl.load(part_l_ptr + base + segs)
        m_max = tl.max(m, 0)
        m_max = tl.where(m_max == float("-inf"), 0.0, m_max)
        w = tl.exp(m - m_max)  # segments with -inf give 0
        l_tot = tl.sum(seg_l * w, 0)
        d = tl.arange(0, D)
        o = tl.load(part_o_ptr + (base + segs)[:, None] * D + d[None, :])  # [NSEG, D]
        o = tl.sum(o * w[:, None], 0) / tl.maximum(l_tot, 1e-30)
        tl.store(
            out_ptr + (q_start + i) * stride_o + h * stride_oh + d,
            o.to(out_ptr.dtype.element_ty),
        )


def _auto_tile(block_m, D):
    """KV tokens per tile: 64 where the shared memory allows it, else 32.

    Shared memory per block: 163 KB on GA100 (sm_80/86 datacenter), 99 KB on sm86
    consumer, 64 KB on Turing. A D=256, BLOCK_M=64 program needs about 104 KB at
    TILE=64. A tile that still does not launch is halved at the call site.
    """
    if block_m <= 32 or D <= 128:
        return 64
    if D == 256 and block_m <= 64:
        return 64
    return 32


class SpecDecodeAttention:
    """Holds the partial buffers; call .run(...) per layer."""

    def __init__(
        self, max_num_reqs, num_heads, head_dim, device, qmax, num_segments=NUM_SEGMENTS
    ):
        # The partial buffers are allocated once, for the longest query block the caller
        # will ever pass (qmax): a CUDA graph captures their addresses, so growing them
        # later would leave the captured decode graph pointing at freed memory.
        self.nseg = num_segments
        self.qmax = qmax
        self.max_num_reqs = max_num_reqs
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        n = max_num_reqs * num_heads * qmax * self.nseg
        self.part_o = torch.empty(n, head_dim, dtype=torch.float32, device=device)
        self.part_m = torch.empty(n, dtype=torch.float32, device=device)
        self.part_l = torch.empty(n, dtype=torch.float32, device=device)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self._dbg_t0 = None

    def _nseg(self):
        """KV segments this launch uses. The combine kernel's tl.arange(0, NSEG)
        needs a power of two, so an override rounds down. Default: every segment
        the partial buffers were allocated for (16), which is what this kernel
        shipped with -- the adaptive count HyperQwen measured is 4.6% slower at
        C8 on the same card, so it is not the default here."""
        override = envs.VLLM_SPEC_ATTN_NSEG
        if not override:
            return self.nseg
        n = max(1, min(self.nseg, override))
        return 1 << (n.bit_length() - 1)

    def _plan(self, q_len, G, D):
        """(BLOCK_M, tokens per tile, tile count). One tile is preferred: every
        extra tile re-reads this request's KV segment."""
        override = envs.VLLM_SPEC_ATTN_BLOCK_M
        rows = q_len * G
        if override:
            block_m = override
        elif rows <= 32:
            block_m = 32
        elif rows <= 64:
            block_m = 64
        else:
            block_m = BLOCK_M_BIG
        block_m = max(block_m, G if G > 1 else 1)
        block_m = 1 << (block_m - 1).bit_length()
        qt = max(1, block_m // G)
        return block_m, qt, triton.cdiv(q_len, qt)

    def _warps(self, block_m, D, ctas):
        """Warps per program: 8 only while the launch still fits in one wave.

        At BLOCK_M=64/D=256 the [BLOCK_M, D] fp32 accumulator does not fit in four
        warps' registers, but eight warps only pay off when each CTA gets its own
        SM: past one wave several CTAs share an SM and the fatter programs lose
        instead. Measured on the 27B geometry (4 KV heads, 16 segments, 74 SMs, so
        C1 is 64 CTAs and C2 is 128) at 32K/128K context, per layer:

            C    t32w4   t32w8   t64w4   t64w8
            1     382     416     343     292
            2     488     813     399     447
            4     757    1273     729     873
            8    1468    2209    1400    1538

        which is why the warp count follows the grid and not just the shape.
        VLLM_SPEC_ATTN_WARPS forces it for A/B work (0 = auto).
        """
        override = envs.VLLM_SPEC_ATTN_WARPS
        if override:
            return override
        if block_m < 128 and D <= 128:
            return 4
        return 8 if ctas <= self.sms else 4

    def run(
        self,
        q,
        key_cache,
        value_cache,
        out,
        cu_seqlens_q,
        seqused_k,
        block_table,
        scale,
        num_reqs,
        max_query_len,
    ):
        Hq, D = q.shape[1], q.shape[2]
        Hkv = key_cache.shape[2]
        G = Hq // Hkv
        assert max_query_len <= self.qmax, (
            "too many query tokens per request for this kernel"
        )
        assert num_reqs <= self.max_num_reqs
        block_m, qt, ntile = self._plan(max_query_len, G, D)
        fit = (q.device, block_m, D, key_cache.dtype)
        tile = envs.VLLM_SPEC_ATTN_TILE or _auto_tile(block_m, D)
        tile = _TILE_FITS.get(fit, tile)
        nseg = self._nseg()
        warps = self._warps(block_m, D, num_reqs * ntile * Hkv * nseg)
        if envs.VLLM_SPEC_ATTN_DEBUG:
            import time as _t

            _t0 = _t.perf_counter()
            if self._dbg_t0 is None or _t0 - self._dbg_t0 > 1.0:
                self._dbg_t0 = _t0
                # .tolist() is a device-to-host copy, which CUDA graph capture
                # rejects; the shapes are the point here, so drop the lengths
                # instead of killing the capture.
                if torch.cuda.is_current_stream_capturing():
                    used = f"<capture, reqs={num_reqs}>"
                else:
                    used = str(seqused_k[:num_reqs].tolist())
                print(
                    f"[spec-attn] reqs={num_reqs} qlen={max_query_len} "
                    f"G={G} D={D} block_m={block_m} qt={qt} ntile={ntile} "
                    f"warps={warps} tile={tile} nseg={nseg} "
                    f"seqused={used}",
                    flush=True,
                )
        grid = (num_reqs * ntile, Hkv, nseg)
        while True:
            try:
                _spec_attn_partial[grid](
                    q,
                    key_cache,
                    value_cache,
                    block_table,
                    seqused_k,
                    cu_seqlens_q,
                    self.part_o,
                    self.part_m,
                    self.part_l,
                    scale,
                    q.stride(0),
                    q.stride(1),
                    key_cache.stride(0),
                    key_cache.stride(1),
                    key_cache.stride(2),
                    value_cache.stride(0),
                    value_cache.stride(1),
                    value_cache.stride(2),
                    block_table.stride(0),
                    G=G,
                    Hq=Hq,
                    QMAX=self.qmax,
                    D=D,
                    BLOCK_SIZE=key_cache.shape[1],
                    BLOCK_M=block_m,
                    TILE=tile,
                    NSEG=nseg,
                    QT=qt,
                    NTILE=ntile,
                    num_warps=warps,
                    num_stages=1,
                )
                break
            except OutOfResources:
                if tile <= 16:
                    raise
                tile //= 2
                _TILE_FITS[fit] = tile
        _spec_attn_combine[(num_reqs, Hq, max_query_len)](
            self.part_o,
            self.part_m,
            self.part_l,
            out,
            cu_seqlens_q,
            out.stride(0),
            out.stride(1),
            Hq=Hq,
            QMAX=self.qmax,
            D=D,
            NSEG=nseg,
            num_warps=4,
        )
        return out
