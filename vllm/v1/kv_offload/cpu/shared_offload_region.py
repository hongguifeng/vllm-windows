# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import errno
import mmap
import os
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm.distributed.device_communicators.shm_broadcast import (
    check_shm_free_space,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up

logger = init_logger(__name__)

# MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)

# Windows has neither POSIX shared memory nor MADV_* flags. The region is a file
# under the temp directory mapped through its handle, and its name can only be
# removed once the mapping is closed (Windows refuses to delete a mapped file).
_IS_WINDOWS = sys.platform == "win32"

# Opt-in: back the region with a pagefile-backed named section instead of a file
# under the temp directory. A section is RAM-backed (no disk I/O when the
# region exceeds RAM) and the kernel frees it once every worker closes it, but
# Windows charges its whole size against the commit limit, so it fails with
# ERROR_COMMITMENT_LIMIT when the pagefile cannot cover it. The file path makes
# no such demand, which is why it stays the default.
_WIN_SECTION_ENV = "VLLM_KV_OFFLOAD_WIN_SECTION"

_ERROR_ALREADY_EXISTS = 183
_ERROR_COMMITMENT_LIMIT = 1455


def _use_win_section() -> bool:
    return _IS_WINDOWS and os.environ.get(_WIN_SECTION_ENV) == "1"


if _IS_WINDOWS:
    import ctypes.wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateFileMappingW.restype = ctypes.wintypes.HANDLE
    _kernel32.CreateFileMappingW.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.wintypes.LPVOID,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.LPCWSTR,
    ]
    _kernel32.MapViewOfFile.restype = ctypes.c_void_p
    _kernel32.MapViewOfFile.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.c_size_t,
    ]
    _kernel32.UnmapViewOfFile.restype = ctypes.wintypes.BOOL
    _kernel32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
    _kernel32.CreateFileW.restype = ctypes.wintypes.HANDLE
    _kernel32.CreateFileW.argtypes = [
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.LPVOID,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.HANDLE,
    ]

    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _FILE_SHARE_ALL = 0x01 | 0x02 | 0x04  # read, write, delete
    _CREATE_NEW = 1
    _OPEN_EXISTING = 3
    _FILE_ATTRIBUTE_NORMAL = 0x80
    _FILE_FLAG_DELETE_ON_CLOSE = 0x04000000
    _ERROR_FILE_EXISTS = 80

    _INVALID_HANDLE_VALUE = ctypes.wintypes.HANDLE(-1).value
    _PAGE_READWRITE = 0x04
    _FILE_MAP_ALL_ACCESS = 0x000F001F


class _WinSection:
    """A pagefile-backed named section mapped into this process.

    Offers the two things the region needs from an mmap: a buffer view and
    ``close()``. It must also release the section handle, and the kernel frees
    the section once every worker has closed both.
    """

    def __init__(self, handle: int, address: int, size: int, name: str) -> None:
        self.name = name
        self.handle = handle
        self.address = address
        self.size = size
        self._array = (ctypes.c_char * size).from_address(address)
        self._closed = False

    def buffer(self) -> memoryview:
        return memoryview(self._array)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _kernel32.UnmapViewOfFile(ctypes.c_void_p(self.address))
        _kernel32.CloseHandle(ctypes.c_void_p(self.handle))


def _as_buffer(obj: object) -> Any:
    """The buffer view of whichever backing this region uses."""
    return obj.buffer() if isinstance(obj, _WinSection) else obj


if _IS_WINDOWS:
    import msvcrt

    def _open_region_fd(path: str, create: bool) -> int:
        """Open the region file asking Windows to delete it on the last close.

        Windows refuses to remove a file while any mapping of it is alive, so
        without this the region had to be left behind and reaped at the next
        start (and a big region meant a big stale file after every crash).
        Delete-on-close keeps the name resolvable for workers that have not
        joined yet and drops the file once the last handle goes away, which is
        what POSIX gives an unlinked-but-open file for free.
        """
        handle = _kernel32.CreateFileW(
            path,
            _GENERIC_READ | _GENERIC_WRITE,
            _FILE_SHARE_ALL,
            None,
            _CREATE_NEW if create else _OPEN_EXISTING,
            _FILE_ATTRIBUTE_NORMAL | _FILE_FLAG_DELETE_ON_CLOSE,
            None,
        )
        if handle == _INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            if err in (_ERROR_FILE_EXISTS, _ERROR_ALREADY_EXISTS):
                raise FileExistsError(err, "region file already exists", path)
            raise OSError(err, f"CreateFileW({path}) failed")
        return msvcrt.open_osfhandle(handle, os.O_RDWR)

else:

    def _open_region_fd(path: str, create: bool) -> int:
        if create:
            return os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        return os.open(path, os.O_RDWR)


def _region_path(engine_id: str) -> str:
    name = f"vllm_offload_{engine_id}.mmap"
    if _IS_WINDOWS:
        folder = os.environ.get("VLLM_OFFLOAD_REGION_DIR") or tempfile.gettempdir()
        if folder and not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, name)
    return f"/dev/shm/{name}"


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    except OSError:
        # Only Windows is allowed to leave the file behind: it is reaped by
        # cleanup() after the mapping is closed, or by the temp directory.
        if not _IS_WINDOWS:
            raise


def _sweep_stale_regions(keep: str) -> None:
    """Remove region files left behind by earlier runs (Windows only).

    Each run uses a fresh engine id, so a file a run could not delete is never
    revisited by that engine's own cleanup. Deleting is safe to attempt: a file
    another process still maps cannot be removed and simply stays.
    """
    if not _IS_WINDOWS:
        return
    folder = os.path.dirname(keep)
    for name in os.listdir(folder):
        if not name.startswith("vllm_offload_") or not name.endswith(".mmap"):
            continue
        path = os.path.join(folder, name)
        if path == keep:
            continue
        if os.path.exists(path):
            _unlink_quietly(path)
            if not os.path.exists(path):
                logger.info("Reclaimed stale offload region %s", path)


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0) -> None:
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if os.fstat(fd).st_nlink == 0:
            raise RuntimeError(
                "Shared offload region creator failed during initialization."
            )
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


def _madvise_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # POSIX-only; mypy on Windows sees an mmap without `madvise`.
    madvise = mmap_obj.madvise  # type: ignore[attr-defined]
    madvise(_MADV_POPULATE_WRITE, offset, length)


def _fallback_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # Touch one byte per page via a read-modify-write so existing bytes are
    # preserved — a peer worker may have already written KV data into this
    # shared mmap by the time we run on a kernel without MADV_POPULATE_WRITE.
    arr = np.frombuffer(_as_buffer(mmap_obj), dtype=np.uint8)
    arr[offset : offset + length : mmap.PAGESIZE] |= 0


def _get_populate_write_fn(
    mmap_obj: mmap.mmap,
) -> Callable[[mmap.mmap, int, int], None]:
    """Select the pre-faulting method once for this mmap."""
    if _IS_WINDOWS or not hasattr(mmap_obj, "madvise"):
        # No madvise on Windows: touch one byte per page instead.
        return _fallback_populate_write
    try:
        _madvise_populate_write(mmap_obj, 0, mmap.PAGESIZE)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        logger.warning(
            "MADV_POPULATE_WRITE is not supported; falling back to per-page "
            "writes for mmap pre-population. Startup may be slower."
        )
        return _fallback_populate_write
    return _madvise_populate_write


class SharedOffloadRegion:
    """Single mmap-backed memory region shared across all workers for a
    vLLM instance.  Workers coordinate via the filesystem: the first worker
    to open the file with O_EXCL becomes the creator and calls ftruncate;
    the rest open the existing file and wait until it reaches the expected
    size.  Each worker then mmap()s the full file.

    File path: /dev/shm/vllm_offload_{engine_id}.mmap.  When a barrier is
    given, the path is unlinked once every worker has mapped the file, so
    the kernel reclaims the memory when the last worker exits, no matter
    how it exits; mappings taken before the unlink stay valid.

    Creator-only population pre-faults the entire region before the barrier
    and requires that barrier to keep joiners from using unpopulated pages.
    ``populate_shard=(index, count)`` pre-faults only this worker's contiguous
    share, for layouts where every worker maps the same bytes.
    """

    BLOCK_SIZE_ALIGNMENT: int = mmap.PAGESIZE

    def __init__(
        self,
        engine_id: str,
        num_chunks: int,
        rank: int | None,
        kv_bytes_per_chunk: int,
        cpu_page_size: int,
        barrier: Callable[[], None] | None = None,
        *,
        creator_memory_check: Callable[[int], None] | None = None,
        populate_only_on_creator: bool = False,
        populate_shard: tuple[int, int] | None = None,
    ) -> None:
        if populate_only_on_creator and barrier is None:
            raise ValueError("Creator-only population requires a barrier.")
        self.page_size = mmap.PAGESIZE
        assert kv_bytes_per_chunk % self.page_size == 0

        self.num_chunks = num_chunks
        self._row_stride = kv_bytes_per_chunk
        self.total_size_bytes = self.num_chunks * self._row_stride

        self.mmap_path = _region_path(engine_id)
        # A file mmap on the POSIX and file-backed Windows paths, a
        # pagefile-backed section on the opt-in Windows one.
        self.mmap_obj: Any = None
        self.fd: Any = None
        self._creator = False  # set True only if this worker creates the region
        self.rank = rank
        if rank is not None:
            # byte offset to this worker's first slot within each chunk row
            self._worker_offset = rank * cpu_page_size
            # exclusive upper bound for this worker's area within each row
            self._worker_area_end = (rank + 1) * cpu_page_size
        try:
            if _use_win_section():
                self.fd = None
                self._open_win_section(engine_id, creator_memory_check)
            else:
                try:
                    self.fd = _open_region_fd(self.mmap_path, create=True)
                except FileExistsError:
                    # Joiner path — another worker created the region first.
                    # Reopen and wait for the file to reach expected size.
                    self.fd = _open_region_fd(self.mmap_path, create=False)
                    _wait_for_file_size(self.fd, self.total_size_bytes)
                    logger.info("Opened existing mmap file %s", self.mmap_path)
                else:
                    # Creator path. We won O_EXCL, so we own the file: any
                    # failure here must clean up so concurrent joiners don't
                    # land on a 0-byte stub and spin in _wait_for_file_size
                    # for the full 30 s timeout.
                    self._creator = True
                    _sweep_stale_regions(self.mmap_path)
                    if creator_memory_check is not None:
                        creator_memory_check(self.total_size_bytes)
                    check_shm_free_space(
                        self.total_size_bytes,
                        shm_path=os.path.dirname(self.mmap_path),
                        allocation_name="CPU KV offload shared region",
                    )
                    os.ftruncate(self.fd, self.total_size_bytes)
                    logger.info(
                        "Created mmap file %s (%.2f GB)",
                        self.mmap_path,
                        self.total_size_bytes / 1e9,
                    )

                if _IS_WINDOWS:
                    self.mmap_obj = mmap.mmap(self.fd, self.total_size_bytes)
                else:
                    # POSIX-only; mypy on Windows sees an mmap without these.
                    self.mmap_obj = mmap.mmap(  # type: ignore[call-arg]
                        self.fd,
                        self.total_size_bytes,
                        flags=mmap.MAP_SHARED,  # type: ignore[attr-defined]
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,  # type: ignore[attr-defined]
                    )

            if populate_only_on_creator and self._creator:
                populate_write_fn = _get_populate_write_fn(self.mmap_obj)
                populate_write_fn(self.mmap_obj, 0, self.total_size_bytes)
        except Exception:
            if hasattr(self, "mmap_obj") and self.mmap_obj is not None:
                self.mmap_obj.close()
                self.mmap_obj = None
            if hasattr(self, "fd") and self.fd is not None:
                os.close(self.fd)
                self.fd = None
            # Unmap and close before unlinking: Windows refuses to delete a
            # mapped file, POSIX does not care either way.
            if self._creator:
                _unlink_quietly(self.mmap_path)
                self._creator = False
            # Peers block inside the barrier until the collective times out if
            # we die before reaching it.  Arrive anyway so every worker calls
            # barrier() exactly once and they fail on their own errors instead
            # of hanging; a failure here must not replace ours.
            if barrier is not None:
                try:
                    barrier()
                except Exception:
                    logger.warning(
                        "Failed to release peers waiting at the mmap barrier",
                        exc_info=True,
                    )
            raise

        if barrier is not None:
            # Every worker has mapped the file once the barrier releases, so
            # its name is no longer needed and dropping it here means no exit
            # path — including SIGKILL — can leak the file.
            try:
                barrier()
            except Exception:
                self.mmap_obj.close()
                os.close(self.fd)
                self.mmap_obj = None
                self.fd = None
                if self._creator:
                    _unlink_quietly(self.mmap_path)
                    self._creator = False
                raise
            if self._creator:
                if _IS_WINDOWS:
                    # A mapped file cannot be removed on Windows; cleanup()
                    # removes it after the mapping is closed.
                    logger.info("Mmap file %s stays until cleanup", self.mmap_path)
                else:
                    _unlink_quietly(self.mmap_path)
                    self._creator = False
                    logger.info("Unlinked mmap file %s", self.mmap_path)

        self._base = torch.frombuffer(_as_buffer(self.mmap_obj), dtype=torch.int8)
        self._views: list[torch.Tensor] = []
        self._canonical_offset = 0
        self.is_pinned: bool = False
        self.pinned_addresses: list[int] = []

        if populate_only_on_creator:
            return

        populate_write_fn = _get_populate_write_fn(self.mmap_obj)

        if populate_shard is not None:
            index, count = populate_shard
            share = round_up(cdiv(self.total_size_bytes, count), self.page_size)
            start = min(index * share, self.total_size_bytes)
            if start < self.total_size_bytes:
                length = min(share, self.total_size_bytes - start)
                populate_write_fn(self.mmap_obj, start, length)
        elif rank is not None:
            # Populate only this worker's pages (one slot per chunk row).
            worker_offset = rank * cpu_page_size
            _t0 = time.perf_counter()
            page_size = self.page_size
            for chunk in range(num_chunks):
                raw_offset = chunk * self._row_stride + worker_offset
                aligned_offset = (raw_offset // page_size) * page_size
                end = raw_offset + cpu_page_size
                aligned_length = end - aligned_offset
                populate_write_fn(self.mmap_obj, aligned_offset, aligned_length)
            logger.debug(
                "MADV_POPULATE_WRITE loop: %d chunks in %.3f s",
                num_chunks,
                time.perf_counter() - _t0,
            )
        else:
            # No rank — populate the entire shared region in one call.
            _t0 = time.perf_counter()
            populate_write_fn(self.mmap_obj, 0, self.total_size_bytes)
            logger.debug(
                "MADV_POPULATE_WRITE entire region: %.3f s", time.perf_counter() - _t0
            )

    def _open_win_section(
        self,
        engine_id: str,
        creator_memory_check: Callable[[int], None] | None,
    ) -> None:
        """Create or join the pagefile-backed section and map it.

        ``CreateFileMappingW`` reports ERROR_ALREADY_EXISTS after returning a
        handle to a section another worker created, which is this platform's
        equivalent of POSIX's O_EXCL election: no wait loop and no stale file.
        """
        size = self.total_size_bytes
        name = f"vllm_offload_{engine_id}"
        # CreateFileMappingW only sets ERROR_ALREADY_EXISTS when it opens an
        # existing section; clear the thread's last error first so a stale value
        # cannot make a fresh creator look like a joiner.
        ctypes.set_last_error(0)
        handle = _kernel32.CreateFileMappingW(
            _INVALID_HANDLE_VALUE,
            None,
            _PAGE_READWRITE,
            size >> 32,
            size & 0xFFFFFFFF,
            name,
        )
        if not handle:
            err = ctypes.get_last_error()
            if err == _ERROR_COMMITMENT_LIMIT:
                raise RuntimeError(
                    f"Cannot back the {size / 1e9:.2f} GB CPU KV offload region "
                    "with a pagefile-backed section: the pagefile cannot cover "
                    f"it (error {err}). Enlarge the pagefile, or unset "
                    f"{_WIN_SECTION_ENV} to use a file-backed region instead."
                )
            raise OSError(err, f"CreateFileMappingW({name}) failed")
        # ERROR_ALREADY_EXISTS means this handle adopted a section another worker
        # created, so its absence is what makes us the creator.
        created = ctypes.get_last_error() != _ERROR_ALREADY_EXISTS
        address = _kernel32.MapViewOfFile(handle, _FILE_MAP_ALL_ACCESS, 0, 0, size)
        if not address:
            err = ctypes.get_last_error()
            _kernel32.CloseHandle(ctypes.c_void_p(handle))
            raise OSError(err, f"MapViewOfFile({name}) failed")

        self.mmap_obj = _WinSection(handle, address, size, name)
        self._creator = created
        if created:
            if creator_memory_check is not None:
                creator_memory_check(size)
            logger.info("Created shared memory section %s (%.2f GB)", name, size / 1e9)
        else:
            logger.info("Opened existing shared memory section %s", name)

    @property
    def base_tensor(self) -> torch.Tensor:
        if self._base is None:
            raise RuntimeError("Shared offload region has been released.")
        return self._base

    def create_next_worker_view(self, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view for this worker, one canonical tensor.

        Must be called once per canonical tensor. The full mmap layout is:

            worker0_chunk0 | worker1_chunk0 | ... | worker{M-1}_chunk0
            worker0_chunk1 | worker1_chunk1 | ... | worker{M-1}_chunk1
            ...

        Each worker_chunk cell is cpu_page_size bytes and holds all canonical
        tensors for that worker and chunk concatenated:
            [ tensor0_data | tensor1_data | ... | tensor{L-1}_data ]

        Consecutive rows are separated by row_stride = cpu_page_size * M.

        Returns an int8 tensor of shape (num_chunks, tensor_page_size) with stride
        (row_stride, 1).  Using int8 keeps stride == bytes, so swap_blocks
        address arithmetic works without any dtype conversion.

        Args:
            tensor_page_size: Bytes per chunk for this tensor.

        """
        assert self.rank is not None
        new_offset = self._worker_offset + tensor_page_size
        assert new_offset <= self._worker_area_end, (
            f"Worker offset {new_offset} exceeds worker area end "
            f"{self._worker_area_end} (overflowed by "
            f"{new_offset - self._worker_area_end} bytes)"
        )
        worker_layer_view = torch.as_strided(
            self._base,
            size=(self.num_chunks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=self._worker_offset,
        )
        self._worker_offset = new_offset
        self._views.append(worker_layer_view)
        return worker_layer_view

    def create_next_canonical_view(self, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view shared by all workers for one
        canonical tensor (canonical layout).

        Must be called once per canonical tensor, instead of
        create_next_worker_view. The full mmap layout is:

            |<-------- canonical area ------->|<-------- unused ------->|
            |  all workers share this area    |                         |
            |                                 |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |
            ^                ^
            _canonical_offset=0, then advances by each tensor's size

        Each canonical_t{i} cell is that tensor's canonical page for the
        chunk. Canonical areas are carved consecutively from the start of
        each chunk row; consecutive rows are separated by row_stride. Every
        worker gets the identical byte ranges and writes only its disjoint
        bytes within them, as described by its canonical mappings — unlike
        create_next_worker_view, which gives each worker a private
        cpu_page_size slot per row.

        The trailing unused bytes exist only when the canonical pages sum to
        less than row_stride: page-alignment padding of the row, or
        deduplication of KV replicated across workers (e.g. the MLA latent),
        where one canonical copy replaces world_size worker copies.

        Args:
            tensor_page_size: Canonical bytes per chunk for this tensor.

        """
        new_offset = self._canonical_offset + tensor_page_size
        assert new_offset <= self._row_stride
        view = torch.as_strided(
            self._base,
            size=(self.num_chunks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=self._canonical_offset,
        )
        self._canonical_offset = new_offset
        self._views.append(view)
        return view

    def create_kv_memoryview(self) -> memoryview:
        """Return a zero-copy memoryview over the entire KV buffer.

        Shape: (num_chunks, row_stride_bytes). Secondary tiers address
        chunk *b* as ``view[b]``.
        """
        kv_tensor = self._base.view(self.num_chunks, self._row_stride)
        np_arr = kv_tensor.numpy()
        assert np_arr.ctypes.data == self._base.data_ptr(), (
            "view()/numpy() created a copy instead of sharing the mmap buffer; "
            "secondary tiers require zero-copy access to primary KV data"
        )
        return memoryview(np_arr)

    def cleanup(self) -> None:
        if self.is_pinned and self._base is not None:
            if current_platform.is_cuda_alike():
                base_ptr = self._base.data_ptr()
                addresses = self.pinned_addresses or [base_ptr]
                for address in reversed(addresses):
                    result = torch.cuda.cudart().cudaHostUnregister(address)
                    if result.value != 0:
                        logger.warning(
                            "cudaHostUnregister failed for rank=%d, "
                            "address=%#x (code=%d)",
                            self.rank,
                            address,
                            result.value,
                        )
                self.pinned_addresses.clear()
            self.is_pinned = False
        # Release views before _base: each view holds a _base reference and a
        # direct StorageImpl reference.  Freeing views first lets both refcounts
        # drop so the storage (which holds the mmap_obj buffer export) is freed
        # before mmap_obj.close() is called below.
        if self._views is not None:
            self._views.clear()
        self._base = None
        if self.mmap_obj:
            try:
                self.mmap_obj.close()
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            self.mmap_obj = None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                logger.warning("Failed to close fd %s", self.fd, exc_info=True)
            self.fd = None
        if self._creator and not _IS_WINDOWS and getattr(self, "mmap_path", None):
            try:
                os.unlink(self.mmap_path)
                logger.info("Removed mmap file %s", self.mmap_path)
            except Exception:
                logger.warning(
                    "Failed to unlink path %s", self.mmap_path, exc_info=True
                )
            self._creator = False
