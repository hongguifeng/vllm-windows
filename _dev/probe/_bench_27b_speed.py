# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#!/usr/bin/env python3
"""Prefill / decode throughput probes for the local Qwen3.8-27B server.

Token-id prompts, fresh random ids every time, so prompt length is exact and the
prefix cache cannot hit. Timing comes from the streamed response: time to first
token is the prefill cost, and the difference between two runs that share a prompt
length but ask for different output lengths is a clean marginal decode rate (no
speculative-decode chunk ambiguity, no prefill in the numerator).

Stages:
  prefill  time to first token vs prompt length, one request at a time
  decode   output rate vs concurrency (1 / 2 / 4 / 8), short prompt
  long     marginal decode rate vs context length, single stream
  cap      how many long contexts actually decode at the same time
"""

import argparse
import concurrent.futures
import json
import random
import statistics
import time

import requests

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "qwen3.8-27b"
MAX_LEN = 262144
TEMP = 0.0


def make_prompt(length):
    return [random.randint(1000, 50000) for _ in range(length)]


def stream_once(prompt_len, max_tokens, timeout=1200.0):
    """Return time to first token and total time for one streamed request."""
    body = {
        "model": MODEL,
        "prompt": make_prompt(prompt_len),
        "max_tokens": max_tokens,
        "temperature": TEMP,
        "stream": True,
        "ignore_eos": True,
    }
    started = time.perf_counter()
    first = None
    last = None
    try:
        resp = requests.post(URL, json=body, stream=True, timeout=timeout)
        if resp.status_code != 200:
            return {"error": f"http {resp.status_code}: {resp.text[:160]}"}
        for raw in resp.iter_lines():
            line = raw.decode("utf-8", "replace")
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            choice = (chunk.get("choices") or [{}])[0]
            if choice.get("text"):
                if first is None:
                    first = time.perf_counter()
                last = time.perf_counter()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if first is None or last is None:
        return {"error": "no tokens streamed"}
    return {
        "ttft": first - started,
        "total": last - started,
        "out": max_tokens,
        "prompt_len": prompt_len,
    }


def run_parallel(count, prompt_len, max_tokens, timeout=1200.0):
    """Fire `count` identical streams and time the whole batch."""
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [
            pool.submit(stream_once, prompt_len, max_tokens, timeout)
            for _ in range(count)
        ]
        results = [fut.result() for fut in concurrent.futures.as_completed(futures)]
    wall = time.perf_counter() - started
    ok = [r for r in results if "error" not in r]
    if not ok:
        return {"n": count, "ok": 0, "errors": [r["error"] for r in results]}
    last_finish = max(r["total"] for r in ok)
    last_ttft = max(r["ttft"] for r in ok)
    decoding_window = last_finish - last_ttft
    out_total = sum(r["out"] for r in ok)
    return {
        "n": count,
        "ok": len(ok),
        "out_total": out_total,
        "wall": wall,
        "decoding_window": decoding_window,
        "aggregate_tps": out_total / decoding_window if decoding_window > 0 else 0.0,
        "per_stream_tps": (
            sum(
                r["out"] / (r["total"] - r["ttft"])
                for r in ok
                if r["total"] > r["ttft"]
            )
            / len(ok)
        ),
        "ttft_max": last_ttft,
        "errors": [r["error"] for r in results if "error" in r],
    }


def marginal_decode(prompt_len, short_out, long_out):
    """Two streams, same prompt, different output length: the difference is decode."""
    short = stream_once(prompt_len, short_out)
    if "error" in short:
        return {"error": short["error"]}
    long = stream_once(prompt_len, long_out)
    if "error" in long:
        return {"error": long["error"]}
    span = long["total"] - short["total"]
    extra = long_out - short_out
    return {
        "ttft": short["ttft"],
        "prefill_tps": prompt_len / short["ttft"] if short["ttft"] > 0 else 0.0,
        "decode_tps": extra / span if span > 0 else 0.0,
        "span": span,
        "ttft_long": long["ttft"],
    }


def stage_prefill(args):
    print("prompt_len  ttft_s  prefill_tok_s")
    for length in (1024, 4096, 8192, 16384, 32768, 65536, 100000, 131072, 200000):
        res = stream_once(length, 1)
        if "error" in res:
            print(f"{length:>9}  ERROR {res['error']}")
            continue
        print(f"{length:>9}  {res['ttft']:>7.2f}  {length / res['ttft']:>12.0f}")


def stage_decode(args):
    print("n  reps  agg_med  agg_min  agg_max  per_stream_med  ttft_med  out_total")
    for count in (1, 2, 4, 8):
        runs = [run_parallel(count, args.prompt, args.out) for _ in range(args.reps)]
        runs = [r for r in runs if r["ok"]]
        if not runs:
            print(f"{count}  ERROR")
            continue
        agg = [r["aggregate_tps"] for r in runs]
        per = [r["per_stream_tps"] for r in runs]
        ttft = [r["ttft_max"] for r in runs]
        print(
            f"{count}  {len(runs)}  {statistics.median(agg):.1f}  "
            f"{min(agg):.1f}  {max(agg):.1f}  {statistics.median(per):.1f}  "
            f"{statistics.median(ttft):.2f}  {sum(r['out_total'] for r in runs)}"
        )


def stage_long(args):
    print("prompt_len  ttft_s  prefill_tok_s  decode_tok_s  ttft_of_long_s")
    for length in (1024, 8192, 32768, 100000, 160000, 200000):
        res = marginal_decode(length, args.short, args.out)
        if "error" in res:
            print(f"{length:>9}  ERROR {res['error']}")
            continue
        print(
            f"{length:>9}  {res['ttft']:>7.2f}  {res['prefill_tps']:>13.0f}  "
            f"{res['decode_tps']:>12.1f}  {res['ttft_long']:>7.2f}"
        )


def stage_decrate(args):
    """Single stream, long output: the window from the first token to the last one
    holds (out - tokens in the first chunk), so out / (total - ttft) is accurate to
    better than 1% once out is in the thousands."""
    print("prompt_len  ttft_s  prefill_tok_s  decode_tok_s  out")
    for length in (1024, 8192, 32768, 100000, 160000, 200000):
        res = stream_once(length, args.out)
        if "error" in res:
            print(f"{length:>9}  ERROR {res['error']}")
            continue
        span = res["total"] - res["ttft"]
        rate = res["out"] / span if span > 0.5 else 0.0
        print(
            f"{length:>9}  {res['ttft']:>7.2f}  {length / res['ttft']:>13.0f}"
            f"  {rate:>12.1f}  {res['out']}"
        )


def stage_raw(args):
    """Single stream at temperature 1: the drafter's proposals almost never match,
    so this is the decode cost with no speculative boost."""
    print("prompt_len  ttft_s  decode_tok_s (no acceptance)  out")
    for length in (32768, 100000, 200000):
        res = stream_once(length, args.out)
        if "error" in res:
            print(f"{length:>9}  ERROR {res['error']}")
            continue
        span = res["total"] - res["ttft"]
        rate = res["out"] / span if span > 0.2 else 0.0
        print(f"{length:>9}  {res['ttft']:>7.2f}  {rate:>18.1f}  {res['out']}")


def stage_cap(args):
    print(
        "n  prompt_len  ok  out_total  aggregate_tps  per_stream_tps  ttft_max  errors"
    )
    for count in (1, 2, 3):
        res = run_parallel(count, args.prompt, args.out)
        if not res["ok"]:
            print(f"{count}  {args.prompt}  0  ERROR {res['errors'][:1]}")
            continue
        print(
            f"{res['n']}  {args.prompt}  {res['ok']}  {res['out_total']}  "
            f"{res['aggregate_tps']:.1f}  {res['per_stream_tps']:.1f}  "
            f"{res['ttft_max']:.2f}  {res['errors'][:1] if res['errors'] else '[]'}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--out", type=int, default=1024)
    parser.add_argument("--short", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    globals()["TEMP"] = args.temp
    globals()["URL"] = args.url
    globals()["MODEL"] = args.model
    if args.prompt + args.out > MAX_LEN:
        raise SystemExit(f"prompt {args.prompt} + out {args.out} exceeds {MAX_LEN}")
    stages = {
        "prefill": stage_prefill,
        "decode": stage_decode,
        "long": stage_long,
        "decrate": stage_decrate,
        "raw": stage_raw,
        "cap": stage_cap,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()
