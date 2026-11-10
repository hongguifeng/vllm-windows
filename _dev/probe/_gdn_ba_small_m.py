# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Is the cuBLAS small-M cliff present for the GDN in_proj_ba GEMM on this card?

HyperQwen measured it on an RTX 3090 (sm_86, cuBLAS 13): [M, 5120] x [5120, 96] bf16
costs 3.9 us at M=1 and 23.8 us at M=2..4, then drops to 4.9 us at M=5. Their
gdn-ba-pad-small-m patch pads those batches to 5 rows for -4.8% engine step.

The cliff is a cuBLAS *heuristic*, so it need not exist on a GA100. This measures
the same shapes here, for the 27B's in_proj_ba (K=5120, N=96) and Flash-Next's
(K=2560) plus a few N, inside one CUDA graph the way the engine replays it.

    CUDA_VISIBLE_DEVICES=2 python _dev/probe/_gdn_ba_small_m.py
"""

import torch


def time_gemm(k, n, m, layers=48, iters=100):
    """Capture `layers` calls in one CUDA graph, then time replayed graphs.

    A graph is what the engine actually replays for a decode step, and it removes
    the launch overhead that otherwise swamps a 5 us GEMM on Windows.
    """
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            torch.nn.functional.linear(x, w, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(layers):
            torch.nn.functional.linear(x, w, out=out)
    for _ in range(20):
        graph.replay()
    torch.accelerator.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.accelerator.synchronize()
    return start.elapsed_time(end) / iters / layers * 1e3  # us per call


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"{'K':>5} {'N':>4} " + " ".join(f"M={m:<6}" for m in range(1, 9)))
    for k, n in ((5120, 96), (2560, 96), (5120, 48), (2560, 120)):
        row = [time_gemm(k, n, m) for m in range(1, 9)]
        print(f"{k:>5} {n:>4} " + " ".join(f"{v:>7.1f}" for v in row))
    print("\nus per F.linear call, 48 calls replayed between the events.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
