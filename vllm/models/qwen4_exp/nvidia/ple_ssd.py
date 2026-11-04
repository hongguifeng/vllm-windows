# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asynchronous PLE row reads from the original safetensors checkpoint."""

import bisect
import copy
import ctypes
import json
import os
import struct
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.logger import init_logger

from .ngram_embedding import Qwen4ExpNGramEmbedding, Qwen4ExpPLEEmbedding

logger = init_logger(__name__)

_IS_WINDOWS = os.name == "nt"

# Win32 constants for opening a checkpoint without tripping over other holders.
_GENERIC_READ = 0x80000000
_FILE_SHARE_ALL = 0x00000007
_OPEN_EXISTING = 3
_FILE_FLAG_RANDOM_ACCESS = 0x10000000


def _open_read_fd(path: str) -> int:
    """Open a read-only file descriptor that coexists with other holders.

    The Windows CRT defaults to denying all sharing, so an open fails whenever an
    antivirus or an indexer holds the file. Ask Win32 for full sharing instead and
    wrap that handle as a CRT descriptor so positional reads work the same way.
    On POSIX this is just ``os.open``.
    """
    if not _IS_WINDOWS:
        return os.open(path, os.O_RDONLY)
    import ctypes
    import msvcrt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    handle = k32.CreateFileW(
        path,
        _GENERIC_READ,
        _FILE_SHARE_ALL,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_RANDOM_ACCESS,
        None,
    )
    if handle in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_last_error(), f"CreateFileW failed: {path}")
    return msvcrt.open_osfhandle(handle, os.O_BINARY)


def _pread(fd: int, count: int, offset: int) -> bytes:
    """Positional read. Windows has no ``os.pread``, so seek and read together."""
    if hasattr(os, "pread"):
        return os.pread(fd, count, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, count)


# PLE storage formats the reader can stream without a dtype conversion: a row
# leaves the checkpoint in the dtype the layer expects and is dequantized once,
# after the lookup, by the embedding method.
_STORAGE_DTYPES = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}

_INLINE_NUMPY_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}

_INLINE_TORCH_DTYPES = {
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}

_STORAGE_BY_NAME = {name: dtype for dtype, name in _STORAGE_DTYPES.items()}


def _safetensors_dtype(dtype: torch.dtype) -> str:
    """Name a torch storage dtype the way a safetensors header does."""
    name = _STORAGE_DTYPES.get(dtype)
    if name is None:
        raise ValueError(f"Unsupported PLE storage dtype: {dtype}")
    return name


def _ple_storage_dtype() -> torch.dtype | None:
    """Return the checkpoint's PLE storage dtype, or None without a config."""
    config = get_current_vllm_config_or_none()
    name = None
    if config is not None:
        for holder in (
            getattr(config.model_config, "hf_text_config", None),
            getattr(config.model_config, "hf_config", None),
        ):
            name = getattr(holder, "ple_embedding_dtype", None)
            if name:
                break
    if not name:
        return None
    dtype = getattr(torch, str(name), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown PLE embedding dtype: {name}")
    return dtype


def _read_inline_tensor(path: str, header_len: int, info: dict) -> torch.Tensor:
    """Materialize one checkpoint tensor that shares a file with PLE shards."""
    begin, end = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(8 + header_len + begin)
        raw = f.read(end - begin)
    shape = info["shape"]
    torch_dtype = _INLINE_TORCH_DTYPES.get(info["dtype"])
    if torch_dtype is not None:
        flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return flat.view(torch_dtype).reshape(shape).clone()
    array = np.frombuffer(raw, dtype=_INLINE_NUMPY_DTYPES[info["dtype"]])
    return torch.from_numpy(array.reshape(shape).copy())


def _is_inline_readable(info: dict) -> bool:
    return (
        info["dtype"] in _INLINE_NUMPY_DTYPES or info["dtype"] in _INLINE_TORCH_DTYPES
    )


# Map an existing pagefile-backed section read-only: the pages stay pageable and
# cost this process no CUDA pin budget, which a second engine cannot afford.
_FILE_MAP_READ = 0x0004


def _open_named_section(name: str, nbytes: int) -> tuple[int, int]:
    """Map a named section created by another process."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenFileMappingW.restype = ctypes.c_void_p
    k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, ctypes.c_wchar_p]
    k32.MapViewOfFile.restype = ctypes.c_void_p
    k32.MapViewOfFile.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]
    handle = k32.OpenFileMappingW(_FILE_MAP_READ, False, name)
    if not handle:
        raise OSError(
            ctypes.get_last_error(),
            f"OpenFileMappingW failed for '{name}'; start the owner service first",
        )
    address = k32.MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, nbytes)
    if not address:
        error = ctypes.get_last_error()
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(ctypes.c_void_p(handle))
        raise OSError(
            error, f"MapViewOfFile failed for '{name}' ({nbytes} bytes requested)"
        )
    return handle, address


def ple_ssd_weights_iterator(files, use_tqdm, strategy, local_expert_ids=None):
    """Yield PLE shards as meta tensors so no shard is ever read during load.

    A shard file may also carry the FP8 scale, so a file is split tensor by
    tensor: shards become meta placeholders and everything else is read inline.
    """
    from vllm.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator,
    )

    storage = _ple_storage_dtype()
    expected = _safetensors_dtype(storage) if storage is not None else None
    regular_files = []
    for path in files:
        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len > 100_000_000:
                raise ValueError(f"Invalid safetensors header: {path}")
            header = json.loads(f.read(header_len))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        shard_keys = [k for k in tensors if ".ngram_embedding.shard_" in k]
        if not shard_keys:
            regular_files.append(path)
            continue
        others = {k: v for k, v in tensors.items() if k not in shard_keys}
        if not all(_is_inline_readable(info) for info in others.values()):
            regular_files.append(path)
            continue
        for name in shard_keys:
            info = tensors[name]
            if expected is None:
                # No config to name the storage format: take it from the file.
                storage = _STORAGE_BY_NAME.get(info["dtype"])
                if storage is None:
                    raise ValueError(
                        f"Unsupported PLE storage format {info['dtype']}: {name}"
                    )
                expected = info["dtype"]
            if info["dtype"] != expected:
                raise ValueError(
                    f"PLE offload expects {expected} checkpoint shards, got "
                    f"{info['dtype']}: {name}"
                )
            yield (name, torch.empty(info["shape"], dtype=storage, device="meta"))
        for name, info in others.items():
            yield (name, _read_inline_tensor(path, header_len, info))
    yield from safetensors_weights_iterator(
        regular_files, use_tqdm, strategy, local_expert_ids
    )


def _percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile, used to describe per-lookup miss counts."""
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(int(q * (len(ordered) - 1)), len(ordered) - 1)]


def _ms_percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(int(q * (len(ordered) - 1)), len(ordered) - 1)]


TRACE_STEPS = 200
TRACE_MARKS = 8
TRACE_ENABLED = os.getenv("VLLM_PLE_SSD_TRACE", "0") == "1"

# The host measures the ids wait from its own clock, so whatever the main
# stream already queued ahead of the preserve point is invisible to it. This
# ring marks where each step's model dispatch begins, which puts that prefix on
# the same device clock the intervals use.
_prefix_free: deque[torch.cuda.Event] = deque()
_prefix_pending: deque[torch.cuda.Event] = deque()


def record_step_prefix() -> None:
    """Mark the start of a step's model work. Called only while tracing."""
    if not TRACE_ENABLED or torch.cuda.is_current_stream_capturing():
        return
    if _prefix_free:
        event = _prefix_free.popleft()
    else:
        event = torch.cuda.Event(enable_timing=True)
    event.record(torch.cuda.current_stream())
    _prefix_pending.append(event)
    while len(_prefix_pending) > TRACE_STEPS:
        _prefix_free.append(_prefix_pending.popleft())


class _TraceSlot:
    """One step's timeline marks, preallocated so tracing allocates nothing."""

    __slots__ = (
        "tokens",
        "events",
        "prefix",
        "h_ids_seen",
        "h_ids_pre_true",
        "h_ids_polls",
        "h_gate",
        "h_gate_end",
        "h_ids",
        "h_ids_end",
        "h_rows",
        "h_h2d",
        "h_pending",
        "h_pending_end",
    )

    def __init__(self, events: list[torch.cuda.Event]) -> None:
        self.tokens = 0
        self.events = events
        self.prefix = None
        for name in self.__slots__[3:]:
            setattr(self, name, 0.0)


class PLESSDNativeReader:
    """Bounded asynchronous reads; the native call releases the Python GIL.

    Linux uses direct AIO through a duplicated O_DIRECT descriptor. Windows
    uses overlapped reads through an I/O completion port; the helper opens the
    checkpoint handles itself and the descriptor the table already holds only
    serves as an identity key for that file.
    """

    def __init__(self, table, library: str, depth: int) -> None:
        if not 1 <= depth <= 4096 or not 1 <= table.row_bytes <= 4096:
            raise ValueError("PLE AIO requires depth and row bytes in [1, 4096]")
        self._lib = ctypes.CDLL(library, use_errno=True)
        self._lib.rows_open.argtypes = [ctypes.c_uint]
        self._lib.rows_open.restype = ctypes.c_void_p
        self._lib.rows_close.argtypes = [ctypes.c_void_p]
        self._lib.rows_close.restype = None
        self._lib.rows_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
        ]
        self._lib.rows_read.restype = ctypes.c_int
        self._reader = self._lib.rows_open(depth)
        self._fds: dict[int, int] = {}
        if not self._reader:
            raise OSError(ctypes.get_errno(), "PLE io_setup failed")
        try:
            if _IS_WINDOWS:
                self._lib.rows_bind.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_wchar_p,
                ]
                self._lib.rows_bind.restype = ctypes.c_int
                self._lib.rows_depth.argtypes = [ctypes.c_void_p]
                self._lib.rows_depth.restype = ctypes.c_int
                for filename, fd in table._fds.items():
                    status = self._lib.rows_bind(
                        self._reader, fd, table._paths[filename]
                    )
                    if status:
                        raise OSError(-status, f"PLE bind failed: {filename}")
                self._depth = self._lib.rows_depth(self._reader)
                self._parts = np.asarray(table._parts, dtype=np.int64)
            else:
                for fd in table._fds.values():
                    self._fds[fd] = os.open(
                        f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT
                    )
                self._depth = depth
                self._parts = np.asarray(table._parts, dtype=np.int64)
                self._parts[:, 2] = [self._fds[fd] for fd in self._parts[:, 2]]
            self.row_bytes = table.row_bytes
        except BaseException:
            self.close()
            raise

    def read(self, rows: list[int]) -> list[tuple[int, bytes]]:
        ids = np.asarray(rows, dtype=np.int64)
        parts = self._parts[np.searchsorted(self._parts[:, 0], ids, side="right") - 1]
        fds = np.ascontiguousarray(parts[:, 2], dtype=np.int32)
        offsets = np.ascontiguousarray(
            parts[:, 3] + (ids - parts[:, 0]) * self.row_bytes, dtype=np.uint64
        )
        out = np.empty((len(ids), self.row_bytes), dtype=np.uint8)
        status = self._lib.rows_read(
            self._reader,
            fds.ctypes.data,
            offsets.ctypes.data,
            len(ids),
            self.row_bytes,
            out.ctypes.data,
        )
        if status:
            raise OSError(-status, "PLE asynchronous SSD read failed")
        return [(row, out[i].tobytes()) for i, row in enumerate(rows)]

    def close(self) -> None:
        if self._reader:
            self._lib.rows_close(self._reader)
            self._reader = None
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class PLESSDTable:
    """Read immutable PLE rows with bounded concurrent I/O and an LRU cache.

    Native AIO or disk workers release the GIL while reading. Neither the
    full table nor whole checkpoint shards are loaded into RAM.
    """

    def __init__(
        self,
        model_path: str,
        prefix: str,
        rows: int,
        dim: int,
        dtype: torch.dtype = torch.bfloat16,
        workers: int = 8,
        cache_mb: int = 128,
        native_library: str | None = None,
        io_depth: int = 256,
        owner: tuple[int, int] | None = None,
    ) -> None:
        if workers < 1 or cache_mb < 0:
            raise ValueError(
                "PLE SSD workers must be positive and cache_mb nonnegative"
            )
        self.dtype = dtype
        self.row_bytes = dim * dtype.itemsize
        expected_dtype = _safetensors_dtype(dtype)
        self.rows = rows
        # Rows outside this rank's ETP range belong to another rank: they are
        # never read from disk and never cached here, only zero-filled for the
        # reduce that reassembles the whole table.
        self.owner = (0, rows) if owner is None else owner
        self._zero_row = bytes(self.row_bytes)
        self.foreign_occ = 0
        self.workers = workers
        self.cache_limit = cache_mb * 1024 * 1024 // (self.row_bytes + 128)
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.hits = self.reads = 0
        # Window-scoped counters, cleared on every report so a logged percentage
        # describes the window beside it instead of the whole process. Hits count
        # distinct rows within a lookup; occurrences count rows as they are asked
        # for, duplicates included, which is what a consumer actually waits on.
        self.demanded_lookups = 0
        self.demanded_hit_rows = 0
        self.demanded_miss_rows = 0
        self.demanded_hit_occ = 0
        self.demanded_miss_occ = 0
        self.demanded_rows = 0
        self.demanded_all_hit = 0
        self.demanded_miss_hist: list[int] = []
        self.lookahead_lookups = 0
        self.lookahead_hit_rows = 0
        self.lookahead_miss_rows = 0
        self._condition = threading.Condition()
        self._reading = False
        self._waiting = 0
        self._fds: dict[str, int] = {}
        self._paths: dict[str, str] = {}
        self._parts: list[tuple[int, int, int, int]] = []
        root = Path(model_path)
        with open(root / "model.safetensors.index.json") as f:
            weight_map = json.load(f)["weight_map"]
        # HF and vLLM use different wrappers around the same decoder layers.
        suffix = prefix[prefix.index("layers.") :] + ".shard_"
        keys = [k for k in weight_map if suffix in k and k.endswith(".weight")]
        keys.sort(key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
        if not keys:
            raise ValueError(f"No checkpoint PLE shards match {prefix}")
        headers = {}
        start = 0
        try:
            for i, key in enumerate(keys):
                if int(key.rsplit("shard_", 1)[1].split(".")[0]) != i:
                    raise ValueError("PLE checkpoint shard indices must be contiguous")
                filename = weight_map[key]
                if filename not in headers:
                    path = root / filename
                    with open(path, "rb") as f:
                        header_len = struct.unpack("<Q", f.read(8))[0]
                        if header_len > 100_000_000:
                            raise ValueError(f"Invalid safetensors header: {path}")
                        headers[filename] = (
                            json.loads(f.read(header_len)),
                            8 + header_len,
                        )
                    fd = _open_read_fd(str(path))
                    self._fds[filename] = fd
                    self._paths[filename] = str(path)
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                header, data_start = headers[filename]
                info = header[key]
                shape = info["shape"]
                if (
                    info["dtype"] != expected_dtype
                    or len(shape) != 2
                    or shape[1] != dim
                ):
                    raise ValueError(
                        f"PLE offload requires {expected_dtype} [rows, {dim}]: {key}"
                    )
                begin, end = info["data_offsets"]
                fd = self._fds[filename]
                if end - begin != shape[0] * self.row_bytes:
                    raise ValueError(f"Invalid PLE tensor byte range: {key}")
                if data_start + end > os.fstat(fd).st_size:
                    raise ValueError(f"Incomplete PLE checkpoint: {filename}")
                self._parts.append((start, start + shape[0], fd, data_start + begin))
                start += shape[0]
            if start != rows:
                raise ValueError(f"PLE table has {start} rows, expected {rows}")
        except BaseException:
            for fd in self._fds.values():
                os.close(fd)
            raise
        self._starts = [p[0] for p in self._parts]
        # Windows seek+read is stateful per descriptor, so workers need a lock
        # per file; POSIX pread needs none.
        self._locks = (
            {fd: threading.Lock() for fd in self._fds.values()} if _IS_WINDOWS else {}
        )
        self._native = None
        self._pool = None
        try:
            if native_library:
                self._native = PLESSDNativeReader(self, native_library, io_depth)
            else:
                self._pool = ThreadPoolExecutor(
                    workers, thread_name_prefix="ple-ssd-io"
                )
        except BaseException:
            for fd in self._fds.values():
                os.close(fd)
            raise

    def _read_rows(self, ids: list[int]) -> list[tuple[int, bytes]]:
        result = []
        for row in ids:
            start, _, fd, offset = self._parts[
                bisect.bisect_right(self._starts, row) - 1
            ]
            offset = offset + (row - start) * self.row_bytes
            if self._locks:
                with self._locks[fd]:
                    data = _pread(fd, self.row_bytes, offset)
            else:
                data = _pread(fd, self.row_bytes, offset)
            if len(data) != self.row_bytes:
                raise OSError(f"Short PLE SSD read for row {row}")
            result.append((row, data))
        return result

    def read(
        self, ids: np.ndarray, output: np.ndarray, *, prefetch: bool = False
    ) -> None:
        """Serialize cache/I/O access, giving demanded rows priority over read-ahead."""
        with self._condition:
            if not prefetch:
                self._waiting += 1
            try:
                while self._reading or (prefetch and self._waiting):
                    self._condition.wait()
                self._reading = True
            finally:
                if not prefetch:
                    self._waiting -= 1
        try:
            self._read(ids, output, prefetch)
        finally:
            with self._condition:
                self._reading = False
                self._condition.notify_all()

    def _read(self, ids: np.ndarray, output: np.ndarray, prefetch: bool) -> None:
        """Fill a byte buffer in request order, preserving duplicate rows."""
        flat = ids.reshape(-1)
        if output.shape != (flat.size, self.row_bytes) or output.dtype != np.uint8:
            raise ValueError("PLE SSD output must be uint8 [number of IDs, row bytes]")
        unique, counts = np.unique(flat, return_counts=True)
        row_ids = unique.tolist()
        if row_ids and (row_ids[0] < 0 or row_ids[-1] >= self.rows):
            raise IndexError("PLE row ID outside checkpoint table")
        found = {}
        missing = []
        hit_occ = miss_occ = 0
        owner_start, owner_end = self.owner
        foreign_occ = 0
        for row, count in zip(row_ids, counts.tolist()):
            if row < owner_start or row >= owner_end:
                found[row] = self._zero_row
                foreign_occ += int(count)
                continue
            cached = self.cache.get(row)
            if cached is None:
                missing.append(row)
                miss_occ += int(count)
            else:
                found[row] = cached
                self.cache.move_to_end(row)
                hit_occ += int(count)
        self.foreign_occ += foreign_occ
        self.hits += len(found)
        self.reads += len(missing)
        if prefetch:
            self.lookahead_lookups += 1
            self.lookahead_hit_rows += len(found)
            self.lookahead_miss_rows += len(missing)
        else:
            self.demanded_lookups += 1
            self.demanded_hit_rows += len(found)
            self.demanded_miss_rows += len(missing)
            self.demanded_hit_occ += hit_occ
            self.demanded_miss_occ += miss_occ
            self.demanded_rows += flat.size
            if not missing:
                self.demanded_all_hit += 1
            self.demanded_miss_hist.append(len(missing))
        if missing:
            # Keep only workers tasks queued, even for a large prefill.
            active_workers = min(self.workers, len(missing))
            if len(missing) < 1024:
                active_workers = min(active_workers, 8)
            results: Iterable[list[tuple[int, bytes]]]
            if self._native is not None:
                results = [self._native.read(missing)]
            else:
                assert self._pool is not None
                chunks = [missing[i::active_workers] for i in range(active_workers)]
                results = self._pool.map(self._read_rows, chunks)
            for result in results:
                for row, data in result:
                    found[row] = data
                    if self.cache_limit:
                        self.cache[row] = data
                        if len(self.cache) > self.cache_limit:
                            self.cache.popitem(last=False)
        data = b"".join(found[row] for row in flat.tolist())
        output.reshape(-1)[:] = np.frombuffer(data, dtype=np.uint8)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        if self._native is not None:
            self._native.close()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class PLESSDRamTable:
    """Serve PLE rows from a named shared section instead of the checkpoint.

    The owning process fills the section once; every process that attaches maps
    the same physical pages, so one copy of the table serves several engines.
    Rows are gathered with numpy, so nothing here is pinned or registered with
    CUDA and no per-process pin budget is spent.
    """

    def __init__(
        self,
        model_path: str,
        prefix: str,
        rows: int,
        dim: int,
        dtype: torch.dtype,
        section: str,
    ) -> None:
        if not _IS_WINDOWS:
            raise RuntimeError("PLE RAM offload requires Windows named sections")
        self.dtype = dtype
        self.row_bytes = dim * dtype.itemsize
        self.rows = rows
        self.owner = (0, rows)
        self.workers = 1
        self.cache_limit = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.hits = self.reads = 0
        self.demanded_lookups = 0
        self.demanded_hit_rows = 0
        self.demanded_miss_rows = 0
        self.demanded_hit_occ = 0
        self.demanded_miss_occ = 0
        self.demanded_rows = 0
        self.demanded_all_hit = 0
        self.demanded_miss_hist: list[int] = []
        self.lookahead_lookups = 0
        self.lookahead_hit_rows = 0
        self.lookahead_miss_rows = 0
        self.foreign_occ = 0
        self._native = None
        # start_prefetch waits for every checkpoint shard to be registered; the
        # shard count comes from the index, no shard header or row is read.
        self._parts = [(0, rows)] * self._count_shards(model_path, prefix)
        nbytes = rows * self.row_bytes
        self._handle, self._address = _open_named_section(section, nbytes)
        buffer = (ctypes.c_uint8 * nbytes).from_address(self._address)
        self._rows = np.frombuffer(buffer, dtype=np.uint8).reshape(rows, self.row_bytes)

    @staticmethod
    def _count_shards(model_path: str, prefix: str) -> int:
        with open(Path(model_path) / "model.safetensors.index.json") as f:
            weight_map = json.load(f)["weight_map"]
        suffix = prefix[prefix.index("layers.") :] + ".shard_"
        return len([k for k in weight_map if suffix in k and k.endswith(".weight")])

    def read(self, ids: np.ndarray, output: np.ndarray, prefetch: bool = True) -> None:
        flat = ids.reshape(-1)
        if output.shape != (flat.size, self.row_bytes) or output.dtype != np.uint8:
            raise ValueError("PLE RAM output must be uint8 [number of IDs, row bytes]")
        if flat.size and (flat.min() < 0 or flat.max() >= self.rows):
            raise IndexError("PLE row ID outside the shared table")
        np.take(self._rows, flat, axis=0, out=output)
        self._account(int(flat.size), prefetch)

    def _account(self, rows: int, prefetch: bool) -> None:
        # Every row is resident, so a lookup can never miss.
        self.hits += rows
        if prefetch:
            self.lookahead_lookups += 1
            self.lookahead_hit_rows += rows
            return
        self.demanded_lookups += 1
        self.demanded_hit_rows += rows
        self.demanded_hit_occ += rows
        self.demanded_rows += rows
        self.demanded_all_hit += 1
        self.demanded_miss_hist.append(0)

    def close(self) -> None:
        import ctypes

        self._rows = None
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        if self._address:
            k32.UnmapViewOfFile(ctypes.c_void_p(self._address))
            self._address = 0
        if self._handle:
            k32.CloseHandle(ctypes.c_void_p(self._handle))
            self._handle = 0


class PLEPromptPrefetcher:
    """Warm a bounded prefix of known prompt rows while CUDA executes chunks."""

    def __init__(self, ngram: Qwen4ExpNGramEmbedding, limit: int) -> None:
        self.table = ngram.ngram_embedding._table
        self.ngram = copy.copy(ngram)
        self.ngram._modules = {}
        self.ngram._parameters = {}
        self.ngram._buffers = {k: v.detach().cpu() for k, v in ngram._buffers.items()}
        self.limit = min(limit, self.table.cache_limit // (2 * ngram.ngram_heads))
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="ple-prompt")
        self._future: Future | None = None
        self._stop = threading.Event()
        self._request_id: str | None = None

    def submit(self, request_id: str, tokens: list[int], start: int) -> None:
        if min(self.limit, len(tokens) - start) < 2048:
            return
        if self._future is not None:
            if not self._future.done():
                return
            self._future.result()
        history = min(start, self.ngram.ngram_size - 1)
        tokens = tokens[start - history : start + self.limit]
        self._request_id = request_id
        self._stop.clear()
        self._future = self._pool.submit(self._prefetch, tokens, history)

    @torch.inference_mode()
    def _prefetch(self, tokens: list[int], history: int) -> None:
        ngram = self.ngram
        context = [ngram.eos_token_id] * (ngram.ngram_size - 1 - history)
        context += tokens[:history]
        ids = ngram.compute_ngram_ids(
            torch.tensor(tokens[history:]),
            torch.tensor([0, len(tokens) - history]),
            torch.tensor([context]),
        ).numpy()
        for start in range(0, len(ids), 256):
            if self._stop.is_set():
                return
            batch = ids[start : start + 256]
            output = np.empty((batch.size, self.table.row_bytes), dtype=np.uint8)
            self.table.read(batch, output, prefetch=True)

    def cancel(self, request_id: str) -> None:
        if request_id == self._request_id:
            self._stop.set()

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=True)
        if self._future is not None:
            self._future.result()


class Qwen4ExpPLESSDEmbedding(Qwen4ExpPLEEmbedding):
    """Prefetch SSD rows while the preceding decoder layer executes on CUDA."""

    supports_prefetch: ClassVar[bool] = True

    def __init__(self, *args, **kwargs) -> None:
        config = get_current_vllm_config()
        if config.parallel_config.data_parallel_size != 1:
            raise ValueError("PLE SSD offload requires data_parallel_size=1")
        super().__init__(*args, **kwargs)
        if self.weight.dtype not in _STORAGE_DTYPES:
            raise ValueError(
                f"PLE offload does not support {self.weight.dtype} embeddings"
            )
        if self.etp_data_parallel_size != 1:
            raise ValueError("PLE SSD offload requires ETP not to span DP")
        # Every vocabulary row has one owner, so a rank streams only the rows in
        # its ETP range and zero-fills the rest; _reduce_etp_embeddings sums the
        # owners' rows back into the full embedding.
        self.row_start = self.shard_indices.org_vocab_start_index
        self.row_end = self.shard_indices.org_vocab_end_index
        options = config.additional_config
        ram_section = os.environ.get("VLLM_PLE_RAM_SECTION", "").strip()
        if ram_section:
            # Attach to a table another service already holds in host RAM; the
            # rows are local memory, so no pin budget and no disk read is spent.
            self._table = PLESSDRamTable(
                config.model_config.model,
                kwargs["prefix"],
                self.org_vocab_size,
                self.embedding_dim,
                self.weight.dtype,
                ram_section,
            )
            self._ram_section = ram_section
        else:
            self._ram_section = None
            self._table = PLESSDTable(
                config.model_config.model,
                kwargs["prefix"],
                self.org_vocab_size,
                self.embedding_dim,
                self.weight.dtype,
                int(options.get("ple_ssd_workers", 8)),
                int(options.get("ple_ssd_cache_mb", 128)),
                options.get("ple_ssd_native_library"),
                int(options.get("ple_ssd_io_depth", 256)),
                owner=(self.row_start, self.row_end),
            )
        self.prompt_prefetcher: PLEPromptPrefetcher | None = None
        self._device = torch.device("cuda", torch.cuda.current_device())
        shape = (kwargs["max_total_tokens"], kwargs["num_ngram_heads"])
        self._ids = torch.empty(shape, dtype=torch.int64, device="cpu", pin_memory=True)
        self._device_ids = torch.empty_like(self._ids, device=self._device)
        self._host = torch.empty(
            (*shape, self.embedding_dim),
            dtype=self.weight.dtype,
            device="cpu",
            pin_memory=True,
        )
        self._gpu = torch.empty_like(self._host, device=self._device)
        self._stream = torch.cuda.Stream(device=self._device)
        self._ids_ready = torch.cuda.Event()
        self._copy_ready = torch.cuda.Event()
        self._previous_use = torch.cuda.Event()
        self._previous_use.record()
        self._pending: Future | None = None
        self._host_ids_pending = False
        self.pending_host_ids = None
        self._coordinator = ThreadPoolExecutor(1, thread_name_prefix="ple-ssd-prefetch")
        self._stats = os.getenv("VLLM_PLE_SSD_STATS", "0") == "1"
        self._stat_wait = 0.0
        self._stat_ids = 0.0
        self._stat_read = 0.0
        self._stat_steps = 0
        self._stat_tokens = 0
        self._trace = os.getenv("VLLM_PLE_SSD_TRACE", "0") == "1"
        # Waiting on an event keeps the interpreter lock, so a coordinator that
        # blocks there stops the thread that is trying to submit the next step.
        # Polling yields the lock instead, at the cost of coarse wake-up timing.
        self._ids_poll = os.getenv("VLLM_PLE_SSD_IDS_POLL", "0") == "1"
        # Events are made once, eight per traced step, and read only when a
        # window closes, so timing never costs a synchronization on the path
        # being timed. Device marks pair up through torch's elapsed_time, which
        # compares one device clock against itself rather than against the host.
        self._trace_events: list[torch.cuda.Event] = []
        self._trace_pool: list[_TraceSlot] = []
        self._trace_active: list[_TraceSlot] = []
        self._trace_index = 0
        self._trace_slot: _TraceSlot | None = None
        if self._trace:
            self._trace_events = [
                torch.cuda.Event(enable_timing=True)
                for _ in range(TRACE_STEPS * TRACE_MARKS)
            ]
            self._trace_pool = [
                _TraceSlot(self._trace_events[i * TRACE_MARKS : (i + 1) * TRACE_MARKS])
                for i in range(TRACE_STEPS)
            ]
            logger.info("PLE SSD timeline tracing on, %d steps per window", TRACE_STEPS)
        if self._ids_poll:
            logger.info("PLE SSD ids wait polls instead of blocking on the event")
        self._loaded_starts: set[int] = set()
        if self._ram_section is not None:
            logger.info(
                "PLE RAM: %.2f GiB shared section '%s' (%s) mapped read-only, "
                "%.2f GiB of rows [%d, %d) of %d, no pin budget spent",
                self.org_vocab_size * self._table.row_bytes / 2**30,
                self._ram_section,
                self.weight.dtype,
                (self.row_end - self.row_start) * self._table.row_bytes / 2**30,
                self.row_start,
                self.row_end,
                self.org_vocab_size,
            )
            return
        logger.info(
            "PLE SSD: %.2f GiB on disk, %.2f GiB in rows [%d, %d) of %d, "
            "%d I/O workers, %d MiB row cache",
            self.org_vocab_size * self._table.row_bytes / 2**30,
            (self.row_end - self.row_start) * self._table.row_bytes / 2**30,
            self.row_start,
            self.row_end,
            self.org_vocab_size,
            self._table.workers,
            int(options.get("ple_ssd_cache_mb", 128)),
        )
        if self._table._native is not None:
            logger.info(
                "PLE SSD uses native %s, queue depth %d (asked %d)",
                "Windows overlapped reads" if _IS_WINDOWS else "Linux AIO",
                self._table._native._depth,
                int(options.get("ple_ssd_io_depth", 256)),
            )

    def allocate_embedding_weight(self, num_embeddings, embedding_dim, dtype):
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="meta")

    def weight_loader(self, param, loaded_weight, checkpoint_start=None) -> None:
        if checkpoint_start is None:
            # Sidecar parameters such as the FP8 scale are not checkpoint
            # splits; the base loader copies them onto the parameter directly.
            super().weight_loader(param, loaded_weight)
            return
        if loaded_weight.dtype != self.weight.dtype:
            raise ValueError(
                "PLE offload requires checkpoint-split weights in the storage dtype"
            )
        self._loaded_starts.add(checkpoint_start)

    def _read_and_copy(self, tokens: int) -> None:
        t0 = time.perf_counter()
        polls = 0
        slot = self._trace_slot
        pre_true = 1 if self._ids_ready.query() else 0
        if self._host_ids_pending:
            # Ids arrived from the host: no device-to-host copy to wait for.
            self._host_ids_pending = False
        elif self._ids_poll:
            while not self._ids_ready.query():
                polls += 1
                time.sleep(0.0002)
        else:
            self._ids_ready.synchronize()
        self._stat_ids += time.perf_counter() - t0
        if slot is not None:
            slot.h_ids = t0
            slot.h_ids_end = time.perf_counter()
            slot.h_ids_polls = polls
            slot.h_ids_pre_true = pre_true
        t0 = time.perf_counter()
        self._table.read(
            self._ids[:tokens].numpy(),
            self._host[:tokens]
            .view(torch.uint8)
            .numpy()
            .reshape(-1, self._table.row_bytes),
        )
        self._stat_read += time.perf_counter() - t0
        if slot is not None:
            slot.h_rows = time.perf_counter()
        self._stat_tokens += tokens
        self._copy_to_gpu(tokens)

    def _copy_to_gpu(self, tokens: int) -> None:
        slot = self._trace_slot
        if slot is not None:
            slot.h_h2d = time.perf_counter()
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            self._gpu[:tokens].copy_(self._host[:tokens], non_blocking=True)
            self._copy_ready.record(self._stream)
            if slot is not None:
                slot.events[6].record(self._stream)

    @partial(eager_break_during_capture, always=True)
    def start_prefetch(self, hidden_states, ngram_ids) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PLE SSD requires eager or breakable CUDA graphs")
        if self._pending is not None:
            raise RuntimeError("Previous PLE SSD lookup has not been consumed")
        if len(self._loaded_starts) != len(self._table._parts):
            raise RuntimeError("PLE checkpoint shards have not all been loaded")
        tokens = ngram_ids.shape[0]
        if os.getenv("VLLM_PLE_IDS_DEBUG", "0") == "1":
            self._dbg_calls = getattr(self, "_dbg_calls", 0) + 1
            if self._dbg_calls % 100 == 0:
                logger.info(
                    "PLE SSD prefetch hook: %d calls, host=%d, avg host cost %.0fus, "
                    "last ids on %s",
                    self._dbg_calls,
                    getattr(self, "_dbg_host", 0),
                    getattr(self, "_dbg_host_us", 0.0)
                    / max(1, getattr(self, "_dbg_host", 0)),
                    ngram_ids.device.type,
                )
        if tokens > self._ids.shape[0]:
            raise ValueError("PLE SSD prefetch exceeds configured token capacity")
        if BreakableCUDAGraphCapture.current() is not None:
            # Captured ID-producing kernels have not executed yet. Actual
            # lookups start on replay, when those kernels have run.
            return
        provider = self.pending_host_ids
        if provider is not None:
            # The graph replays only this hook, so the per-step host ids are
            # handed over here instead of through the model's forward kwargs.
            self.pending_host_ids = None
            t0 = time.perf_counter()
            try:
                host_ids = provider()
            except Exception:
                logger.exception("PLE host ids provider failed; using CUDA ids")
                host_ids = None
            if host_ids is not None:
                ngram_ids = host_ids
                tokens = ngram_ids.shape[0]
                if os.getenv("VLLM_PLE_IDS_DEBUG", "0") == "1":
                    self._dbg_host = getattr(self, "_dbg_host", 0) + 1
                    self._dbg_host_us = (
                        getattr(self, "_dbg_host_us", 0.0)
                        + (time.perf_counter() - t0) * 1e6
                    )
        # Host staging must outlive H2D; device staging must outlive its consumer.
        slot: _TraceSlot | None = None
        if self._trace:
            slot = self._trace_pool[self._trace_index]
            self._trace_index = (self._trace_index + 1) % TRACE_STEPS
            slot.tokens = tokens
            slot.prefix = _prefix_pending.pop() if _prefix_pending else None
            self._trace_active.append(slot)
            self._trace_slot = slot
            slot.h_gate = time.perf_counter()
        self._copy_ready.synchronize()
        if slot is not None:
            slot.h_gate_end = time.perf_counter()
        self._stream.wait_event(self._previous_use)
        if ngram_ids.device.type == "cpu":
            # Ids already on the host: no preserve copy and no device-to-host
            # copy, so the row read starts without waiting for the step's stream.
            self._ids[:tokens].copy_(ngram_ids)
            self._host_ids_pending = True
            self._pending = self._coordinator.submit(self._read_and_copy, tokens)
            return
        # Preserve IDs before the next graph segment reuses their pool slot.
        self._device_ids[:tokens].copy_(ngram_ids)
        if slot is not None:
            slot.events[0].record(torch.cuda.current_stream())
        self._stream.wait_stream(torch.cuda.current_stream())
        if slot is not None:
            slot.events[1].record(self._stream)
            slot.events[2].record(self._stream)
        with torch.cuda.stream(self._stream):
            if slot is not None:
                slot.events[3].record(self._stream)
            self._ids[:tokens].copy_(self._device_ids[:tokens], non_blocking=True)
            self._ids_ready.record(self._stream)
            if slot is not None:
                slot.events[4].record(self._stream)
                slot.events[5].record(self._stream)
        self._pending = self._coordinator.submit(self._read_and_copy, tokens)

    def _flush_trace(self) -> None:
        """Report the traced window stratified by step shape, then free the slots.

        Device intervals come from elapsed_time between event pairs, so they
        compare one device clock against itself; host intervals come from one
        monotonic host clock. The two are compared by totals rather than bridged,
        because there is no cheap way to map a device clock onto a host clock.
        """
        if not self._trace_active:
            return
        torch.cuda.synchronize(self._device)
        names = ("p->w", "w->j", "j->s", "copy", "s->e", "e->h", "h->c")
        pairs = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7))
        groups: dict[int, list[_TraceSlot]] = {}
        for slot in self._trace_active:
            groups.setdefault(slot.tokens, []).append(slot)
        gaps: dict[int, list[float]] = {}
        previous: _TraceSlot | None = None
        for slot in self._trace_active:
            if previous is not None and previous.h_pending > 0.0:
                gaps.setdefault(slot.tokens, []).append(
                    previous.events[7].elapsed_time(slot.events[5])
                )
            previous = slot
        for tokens in sorted(groups):
            slots = groups[tokens]
            device: dict[str, list[float]] = {name: [] for name in names}
            device["chain"] = []
            device["prefix"] = []
            host: dict[str, list[float]] = {
                "gate": [],
                "ids": [],
                "rows": [],
                "pending": [],
            }
            for slot in slots:
                events = slot.events
                total = 0.0
                for name, (a, b) in zip(names, pairs):
                    value = events[a].elapsed_time(events[b])
                    device[name].append(value)
                    total += value
                device["chain"].append(total)
                if slot.prefix is not None:
                    device["prefix"].append(slot.prefix.elapsed_time(events[0]))
                host["gate"].append(slot.h_gate_end - slot.h_gate)
                host["ids"].append(slot.h_ids_end - slot.h_ids)
                host["rows"].append(slot.h_rows - slot.h_ids_end)
                host["pending"].append(slot.h_pending_end - slot.h_pending)
            parts = [
                f"{name} {1e3 * _ms_percentile(device[name], 0.5):.2f}/"
                f"{1e3 * _ms_percentile(device[name], 0.95):.2f}"
                for name in names
            ]
            logger.info(
                "PLE trace device (tokens=%d, n=%d, p50/p95 us): %s",
                tokens,
                len(slots),
                ", ".join(parts),
            )
            logger.info(
                "PLE trace chain (tokens=%d): p50 %.2f p95 %.2f us; host "
                "gate %.2f/%.2f ids %.2f/%.2f rows %.2f/%.2f "
                "pending %.2f/%.2f us",
                tokens,
                1e3 * _ms_percentile(device["chain"], 0.5),
                1e3 * _ms_percentile(device["chain"], 0.95),
                1e6 * _ms_percentile(host["gate"], 0.5),
                1e6 * _ms_percentile(host["gate"], 0.95),
                1e6 * _ms_percentile(host["ids"], 0.5),
                1e6 * _ms_percentile(host["ids"], 0.95),
                1e6 * _ms_percentile(host["rows"], 0.5),
                1e6 * _ms_percentile(host["rows"], 0.95),
                1e6 * _ms_percentile(host["pending"], 0.5),
                1e6 * _ms_percentile(host["pending"], 0.95),
            )
            logger.info(
                "PLE trace ids (tokens=%d): wait p50 %.2f p95 %.2f us, "
                "polls p50 %.1f, us per poll %.2f, ready before waiting in "
                "%d of %d steps, seen true by main thread in %d of %d steps",
                tokens,
                1e6 * _ms_percentile(host["ids"], 0.5),
                1e6 * _ms_percentile(host["ids"], 0.95),
                _percentile([s.h_ids_polls for s in slots], 0.5),
                1e6
                * _ms_percentile(host["ids"], 0.5)
                / max(_percentile([s.h_ids_polls for s in slots], 0.5), 1.0),
                sum(1 for s in slots if s.h_ids_pre_true > 0.0),
                len(slots),
                sum(1 for s in slots if s.h_ids_seen > 0.0),
                len(slots),
            )
            gap = gaps.get(tokens, [])
            logger.info(
                "PLE trace step gap (tokens=%d): previous consumer to ids "
                "landed p50 %.2f p95 %.2f us over %d steps",
                tokens,
                1e3 * _ms_percentile(gap, 0.5),
                1e3 * _ms_percentile(gap, 0.95),
                len(gap),
            )
            logger.info(
                "PLE trace prefix (tokens=%d): model dispatch to preserve "
                "p50 %.2f p95 %.2f us over %d steps",
                tokens,
                1e3 * _ms_percentile(device["prefix"], 0.5),
                1e3 * _ms_percentile(device["prefix"], 0.95),
                len(device["prefix"]),
            )
            for slot in slots:
                if slot.prefix is not None:
                    _prefix_free.append(slot.prefix)
                    slot.prefix = None
        self._trace_active = []

    @partial(eager_break_during_capture, always=True)
    def _finalize_prefetch(self, output: torch.Tensor) -> None:
        if BreakableCUDAGraphCapture.current() is not None:
            output.zero_()
            return
        if self._pending is None:
            raise RuntimeError("PLE SSD lookup was not prefetched")
        t0 = time.perf_counter()
        self._pending.result()
        self._stat_wait += time.perf_counter() - t0
        slot = self._trace_slot
        if slot is not None:
            slot.h_pending = t0
            slot.h_pending_end = time.perf_counter()
            slot.h_ids_seen = time.perf_counter() if self._ids_ready.query() else 0.0
            slot.events[7].record(torch.cuda.current_stream())
        self._pending = None
        self._trace_slot = None
        self._stat_steps += 1
        if self._trace and self._stat_steps % TRACE_STEPS == 0:
            self._flush_trace()
        if self._stats and self._stat_steps % 200 == 0:
            table = self._table
            logger.info(
                "PLE SSD stats over %d steps: wait %.2f ms/step, "
                "row assembly %.2f ms/step, ids wait %.2f ms/step",
                self._stat_steps,
                1e3 * self._stat_wait / self._stat_steps,
                1e3 * self._stat_read / self._stat_steps,
                1e3 * self._stat_ids / self._stat_steps,
            )
            rows = table.demanded_hit_rows + table.demanded_miss_rows
            occ = table.demanded_hit_occ + table.demanded_miss_occ
            lookups = table.demanded_lookups
            logger.info(
                "PLE decode window: %d lookups, %.1f rows per lookup, "
                "%.1f%% unique hits, %.1f%% row hits, %.1f%% all-hit "
                "lookups, miss p50/p95/p99 %d/%d/%d, "
                "%d lookahead lookups",
                lookups,
                table.demanded_rows / lookups if lookups else 0.0,
                100 * table.demanded_hit_rows / rows if rows else 0.0,
                100 * table.demanded_hit_occ / occ if occ else 0.0,
                100 * table.demanded_all_hit / lookups if lookups else 0.0,
                _percentile(table.demanded_miss_hist, 0.5),
                _percentile(table.demanded_miss_hist, 0.95),
                _percentile(table.demanded_miss_hist, 0.99),
                table.lookahead_lookups,
            )
            self._stat_wait = 0.0
            self._stat_read = 0.0
            self._stat_ids = 0.0
            self._stat_steps = 0
            table.hits = table.reads = 0
            table.demanded_lookups = 0
            table.demanded_hit_rows = 0
            table.demanded_miss_rows = 0
            table.demanded_hit_occ = 0
            table.demanded_miss_occ = 0
            table.demanded_rows = 0
            table.demanded_all_hit = 0
            table.demanded_miss_hist = []
            table.lookahead_lookups = 0
            table.lookahead_hit_rows = 0
            table.lookahead_miss_rows = 0
        torch.cuda.current_stream().wait_event(self._copy_ready)
        embeddings = self._gpu[: output.shape[0]].flatten(-2)
        output.copy_(self._reduce_etp_embeddings(embeddings))
        self._previous_use.record()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = torch.empty(
            (hidden_states.shape[0], self._gpu.shape[1] * self.embedding_dim),
            dtype=self.weight.dtype,
            device=hidden_states.device,
        )
        self._finalize_prefetch(output)
        return output

    def close(self) -> None:
        self._coordinator.shutdown(wait=True)
        try:
            if self.prompt_prefetcher is not None:
                self.prompt_prefetcher.close()
            self._stream.synchronize()
        finally:
            self._table.close()
