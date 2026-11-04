"""Build an FP8 n-gram table from the BF16 one and a served checkpoint.

The engine's pinned-host PLE path (``ple_embedding_dtype: float8_e4m3fn``)
expects the table as fp8 with one global scale. Downloading halt95's table is
~48 GiB at 3 MB/s here, so quantise the local BF16 table instead:

  pass 1  global absmax over the 128 shards (read only)
  pass 2  q = round(t / scale) as e4m3, one safetensors file per shard

Then hard-link every other file of the source checkpoint and write a merged
index plus a config that names the fp8 table, so SERVED is a drop-in model dir.

    python _dev/probe/_ple_fp8_build.py --served D:\models\Qwen3.8-Flash-Next-3bpw-fp8ple
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TABLE_SHARD = "model-00001-of-00011.safetensors"
E4M3_MAX = 448.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=r"D:\models\Qwen3.8-Flash-Next-AutoRound-3bpw-MTP")
    ap.add_argument("--shards", default=r"D:\models\Qwen3.8-Flash-Next-plefp8-shards")
    ap.add_argument("--served", default=r"D:\models\Qwen3.8-Flash-Next-3bpw-fp8ple")
    args = ap.parse_args()
    src = Path(args.source)
    shards = Path(args.shards)
    served = Path(args.served)
    shards.mkdir(parents=True, exist_ok=True)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    wmap: dict[str, str] = index["weight_map"]
    table = {k: v for k, v in wmap.items() if ".ngram_embedding." in k}
    if {v for v in table.values()} != {TABLE_SHARD}:
        raise SystemExit(f"table is not alone in {TABLE_SHARD}; wrong checkpoint?")
    shard_names = sorted(k for k in table if k.endswith(".weight"))
    print(f"{len(shard_names)} table shards, {len(table)} tensors", flush=True)

    f = safe_open(str(src / TABLE_SHARD), framework="pt", device="cpu")
    t0 = time.perf_counter()
    absmax = 0.0
    for i, name in enumerate(shard_names):
        t = f.get_tensor(name)
        absmax = max(absmax, float(t.abs().max()))
        if (i + 1) % 16 == 0:
            print(f"  scan {i + 1}/{len(shard_names)}: absmax {absmax:.6g} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    scale = absmax / E4M3_MAX if absmax > 0 else 1.0
    print(f"global absmax {absmax:.6g} -> scale {scale:.6g}", flush=True)

    scale_t = torch.tensor([scale], dtype=torch.float32)
    new_map: dict[str, str] = {}
    t0 = time.perf_counter()
    for i, name in enumerate(shard_names):
        t = f.get_tensor(name)
        q = (t.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        out = f"model-plefp8-{i:05d}.safetensors"
        payload = {name: q}
        if i == 0:
            payload["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = scale_t
        save_file(payload, str(shards / out), metadata={"format": "pt"})
        new_map[name] = out
        if i == 0:
            new_map[
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
            ] = out
        if (i + 1) % 16 == 0:
            print(f"  write {i + 1}/{len(shard_names)} ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

    # Served dir: hard links for everything the table shard does not hold.
    served.mkdir(parents=True, exist_ok=True)
    linked = 0
    for p in src.iterdir():
        if p.name in (TABLE_SHARD, "model.safetensors.index.json", "config.json"):
            continue
        if not p.is_file() or p.name.startswith("."):
            continue
        dst = served / p.name
        if dst.exists():
            continue
        os.link(p, dst)
        linked += 1
    for p in shards.iterdir():
        dst = served / p.name
        if dst.exists():
            continue
        os.link(p, dst)

    merged = {k: v for k, v in wmap.items() if ".ngram_embedding." not in k}
    merged.update(new_map)
    (served / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index.get("metadata", {}), "weight_map": merged}, indent=1)
    )
    cfg = json.loads((src / "config.json").read_text())
    target = cfg["text_config"] if "text_config" in cfg else cfg
    target["ple_embedding_dtype"] = "float8_e4m3fn"
    (served / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"served {served}: {len(merged)} tensors, {linked} files linked", flush=True)
    print(f"table bytes: {sum(p.stat().st_size for p in shards.iterdir()) / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
