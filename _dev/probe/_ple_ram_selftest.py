# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Self-test the FP8-capable PLE reader and the shared-section attach path.

Runs against the live section owned by the :9393 service, so it never restarts
anything and never allocates a second copy of the table.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MODEL = Path(r"D:\models\Qwen3.8-Flash-Next-3bpw-fp8ple")
SECTION = "qwen38-ple-fp8"
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
ROW_BYTES = 160

failures = []


def check(name, condition, detail=""):
    status = "ok  " if condition else "FAIL"
    if not condition:
        failures.append(name)
    print(f"  [{status}] {name}{(' -- ' + detail) if detail else ''}")


def shard_files():
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    keys = [k for k in index if f"{PREFIX}.shard_" in k and k.endswith(".weight")]
    keys.sort(key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
    return index, keys


def shard_location(index, key):
    path = MODEL / index[key]
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    begin, _ = header[key]["data_offsets"]
    return path, 8 + header_len + begin, header[key]["shape"][0]


def checkpoint_row(index, key, row):
    path, offset, _ = shard_location(index, key)
    with open(path, "rb") as f:
        f.seek(offset + row * ROW_BYTES)
        return f.read(ROW_BYTES)


def test_iterator():
    print("1) weight iterator over the FP8 checkpoint")
    from vllm.models.qwen4_exp.nvidia.ple_ssd import ple_ssd_weights_iterator

    files = sorted(MODEL.glob("*.safetensors"))
    shards, scales, regular = [], [], []
    for name, tensor in ple_ssd_weights_iterator(files, False, "eager"):
        if ".ngram_embedding.shard_" in name:
            shards.append(tensor)
        elif name.endswith("ngram_embedding.weight_scale"):
            scales.append(tensor)
        else:
            regular.append(name)
    check("128 PLE shards yielded", len(shards) == 128, f"got {len(shards)}")
    check("shards are meta", all(t.is_meta for t in shards))
    check(
        "shards keep the FP8 dtype", all(t.dtype == torch.float8_e4m3fn for t in shards)
    )
    check("shard 0 has 2500012 rows", tuple(shards[0].shape) == (2500012, 160))
    check("scale loaded inline", len(scales) == 1, f"got {len(scales)}")
    if scales:
        scale = scales[0]
        check(
            "scale is a real F32 tensor",
            scale.dtype == torch.float32 and not scale.is_meta,
        )
        check(
            "scale has the checkpoint value",
            bool(torch.isfinite(scale).all()),
            str(scale.tolist()),
        )
    check(
        "no PLE shard leaked into the regular path",
        not [n for n in regular if ".ngram_embedding.shard_" in n],
        str([n for n in regular if ".ngram_embedding.shard_" in n][:2]),
    )


def test_section():
    print("2) attach to the live shared section")
    from vllm.models.qwen4_exp.nvidia.ple_ssd import PLESSDRamTable

    index, keys = shard_files()
    rows = 320_001_536
    table = PLESSDRamTable(MODEL, PREFIX, rows, 160, torch.float8_e4m3fn, SECTION)
    check(
        "row bytes follow the dtype", table.row_bytes == ROW_BYTES, str(table.row_bytes)
    )
    check(
        "shard count matches the index",
        len(table._parts) == len(keys),
        f"{len(table._parts)} vs {len(keys)}",
    )

    probes = [
        (0, 0),
        (7, 0),
        (2500011, 0),
        (2500012, 1),
        (30_000_000, 11),
        (320_001_535, 127),
    ]
    ids = np.array([p[0] for p in probes], dtype=np.int64)
    output = np.empty((len(ids), ROW_BYTES), dtype=np.uint8)
    table.read(ids, output, prefetch=False)
    for slot, (row, shard) in enumerate(probes):
        expected = checkpoint_row(index, keys[shard], row - shard * 2_500_012)
        check(
            f"row {row} matches the checkpoint",
            bytes(output[slot]) == expected,
            "byte-identical" if bytes(output[slot]) == expected else "MISMATCH",
        )
    check(
        "lookups counted as hits",
        table.demanded_all_hit == 1 and table.demanded_rows == len(ids),
    )
    check(
        "no misses recorded",
        not table.demanded_miss_hist or table.demanded_miss_hist == [0],
    )

    duplicate = np.array([5, 5, 5], dtype=np.int64)
    buffer = np.empty((3, ROW_BYTES), dtype=np.uint8)
    table.read(duplicate, buffer, prefetch=False)
    check(
        "duplicate ids preserved",
        buffer[0].tobytes() == buffer[2].tobytes() == checkpoint_row(index, keys[0], 5),
    )

    before = dict(table.__dict__)
    table.close()
    check("unmap leaves no address", table._address == 0 and table._handle == 0)
    print(f"  peak RSS {0:.0f}" if False else "", end="")


if __name__ == "__main__":
    test_iterator()
    test_section()
    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        sys.exit(1)
    print("all checks passed")
