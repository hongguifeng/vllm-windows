"""Which host allocations survive cudaHostRegister on Windows?

Each case runs in its own process because a device fault poisons the context.
Usage: python _hostreg_probe.py <control|virtualalloc|pagefile|filemap>
"""

import ctypes
import os
import sys
from ctypes import wintypes

import torch

CASE = sys.argv[1]
NBYTES = int(sys.argv[2]) << 20 if len(sys.argv) > 2 else 64 << 20
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
PTR = sys.argv[4] if len(sys.argv) > 4 else "device"
DO_PIN = not (len(sys.argv) > 5 and sys.argv[5] == "nopin")
PATTERN = 0xA5

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
k32.CreateFileMappingW.restype = wintypes.HANDLE
k32.CreateFileMappingW.argtypes = [
    wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.LPCWSTR,
]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                              wintypes.DWORD, ctypes.c_size_t]
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                            wintypes.HANDLE]

PAGE_READWRITE = 0x04
MEM_COMMIT_RESERVE = 0x1000 | 0x2000
FILE_MAP_ALL_ACCESS = 0xF001F

torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
cudart = ctypes.CDLL(os.path.join(torch_lib, "cudart64_13.dll"))
cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
cudart.cudaHostRegister.restype = ctypes.c_int
cudart.cudaHostGetDevicePointer.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint
]
cudart.cudaHostGetDevicePointer.restype = ctypes.c_int
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
cudart.cudaMemcpy.restype = ctypes.c_int
cudart.cudaDeviceSynchronize.restype = ctypes.c_int
cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
cudart.cudaGetErrorString.restype = ctypes.c_char_p

torch.cuda.init()
torch.zeros(1024, device="cuda")  # force context creation

handle = view = addr = None
if CASE == "control":
    buf = torch.empty(NBYTES, dtype=torch.uint8, pin_memory=True)
    addr = buf.data_ptr()
elif CASE == "virtualalloc":
    addr = k32.VirtualAlloc(None, NBYTES, MEM_COMMIT_RESERVE, PAGE_READWRITE)
elif CASE == "pagefile":
    handle = k32.CreateFileMappingW(
        wintypes.HANDLE(-1), None, PAGE_READWRITE, NBYTES >> 32, NBYTES & 0xFFFFFFFF, None
    )
    if not handle:
        raise OSError(ctypes.get_last_error(), "CreateFileMappingW(pagefile)")
    view = k32.MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, NBYTES)
    addr = view
elif CASE == "filemap":
    path = r"D:\vllm-offload\probe_hostreg.mmap"
    file_handle = k32.CreateFileW(
        path, 0xC0000000, 0x7, None, 2, 0x80, None  # GENERIC_RW, ALL share, OPEN_ALWAYS, NORMAL
    )
    if file_handle == wintypes.HANDLE(-1):
        raise OSError(ctypes.get_last_error(), "CreateFileW")
    handle = k32.CreateFileMappingW(
        file_handle, None, PAGE_READWRITE, NBYTES >> 32, NBYTES & 0xFFFFFFFF, None
    )
    if not handle:
        raise OSError(ctypes.get_last_error(), "CreateFileMappingW(file)")
    view = k32.MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, NBYTES)
    addr = view
else:
    raise SystemExit(f"unknown case {CASE}")

if not addr:
    raise OSError(ctypes.get_last_error(), "allocation failed")

print(f"[{CASE}] host address 0x{addr:x}")

rc = 0
device_ptr = ctypes.c_void_p()
if DO_PIN:
    rc = cudart.cudaHostRegister(ctypes.c_void_p(addr), NBYTES, 0)
    print(f"[{CASE}] cudaHostRegister -> {rc} ({cudart.cudaGetErrorString(rc).decode()})")
else:
    print(f"[{CASE}] registration skipped (control)")
if rc == 0:
    rc = cudart.cudaHostGetDevicePointer(ctypes.byref(device_ptr), ctypes.c_void_p(addr), 0)
    print(f"[{CASE}] cudaHostGetDevicePointer -> {rc} "
          f"({cudart.cudaGetErrorString(rc).decode()}) 0x{device_ptr.value or 0:x}")

# swap_blocks_batch hands the raw host pointer to the copy API, so test that too.
target = addr if PTR == "host" else device_ptr.value
print(f"[{CASE}] copying through {'host VA' if PTR == 'host' else 'device ptr'} "
      f"0x{target:x}")

source = torch.full((NBYTES,), PATTERN, dtype=torch.uint8, device="cuda")
raw = (ctypes.c_ubyte * NBYTES).from_address(addr)
SLICE = min(int(sys.argv[6]) << 20, NBYTES) if len(sys.argv) > 6 else NBYTES
for round_index in range(ROUNDS):
    offset = 0
    while offset < NBYTES:
        rc = cudart.cudaMemcpy(ctypes.c_void_p(target + offset),
                               ctypes.c_void_p(source.data_ptr() + offset),
                               SLICE, 4)  # cudaMemcpyDeviceToDevice
        if rc != 0:
            print(f"[{CASE}/{PTR}] slice at {offset >> 20} MiB -> {rc} "
                  f"({cudart.cudaGetErrorString(rc).decode()})")
            break
        offset += SLICE
    ok = rc == 0 and raw[0] == PATTERN and raw[NBYTES - 1] == PATTERN
    rc_sync = cudart.cudaDeviceSynchronize()
    print(f"[{CASE}/{PTR}] round {round_index}: {offset >> 20} MiB copied, "
          f"slice rc {rc} ({cudart.cudaGetErrorString(rc).decode()}), "
          f"sync {rc_sync} ({cudart.cudaGetErrorString(rc_sync).decode()}), "
          f"bytes correct: {ok}")
    rc = rc or rc_sync
    if rc != 0 or not ok:
        break

print(f"[{CASE}/{PTR}] RESULT: {'OK' if ok and rc == 0 else 'FAILED'}")
