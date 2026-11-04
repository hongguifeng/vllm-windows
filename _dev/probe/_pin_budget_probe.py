"""Pin one host region, then register another, and copy through the second.

Mirrors the production sequence (large table pinned first, then the KV tier
registered) to see whether a registration that reports success is usable.

Usage: python _pin_budget_probe.py <pin_gib> <register_gib> [host|device]
"""

import ctypes
import sys
import time
from ctypes import wintypes

import torch

PIN_GIB = float(sys.argv[1])
REG_GIB = float(sys.argv[2])
PTR = sys.argv[3] if len(sys.argv) > 3 else "device"
CHUNK = 1 << 30
SLICE = 256 << 20
ROUNDS = 3

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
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
FILE_MAP_ALL_ACCESS = 0xF001F

torch_lib = __import__("os").path.join(__import__("os").path.dirname(torch.__file__), "lib")
cudart = ctypes.CDLL(__import__("os").path.join(torch_lib, "cudart64_13.dll"))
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


def err(rc):
    return f"{rc} ({cudart.cudaGetErrorString(rc).decode()})"


torch.cuda.init()
torch.zeros(1024, device="cuda")

pin_bytes = int(PIN_GIB * (1 << 30))
reg_bytes = int(REG_GIB * (1 << 30))

if pin_bytes:
    handle = k32.CreateFileMappingW(
        wintypes.HANDLE(-1), None, PAGE_READWRITE,
        pin_bytes >> 32, pin_bytes & 0xFFFFFFFF, None,
    )
    if not handle:
        raise OSError(ctypes.get_last_error(), "CreateFileMapping(pin)")
    addr = k32.MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, pin_bytes)
    if not addr:
        raise OSError(ctypes.get_last_error(), "MapViewOfFile(pin)")
    started = time.perf_counter()
    done = 0
    while done < pin_bytes:
        size = min(CHUNK, pin_bytes - done)
        rc = cudart.cudaHostRegister(ctypes.c_void_p(addr + done), size, 0)
        if rc != 0:
            print(f"[pin] chunk at {done >> 30} GiB -> {err(rc)}")
            break
        done += size
    print(f"[pin] {PIN_GIB:.2f} GiB requested, {done / (1 << 30):.2f} GiB registered "
          f"in {time.perf_counter() - started:.1f} s")

path = r"D:\vllm-offload\probe_tier.mmap"
file_handle = k32.CreateFileW(path, 0xC0000000, 0x7, None, 2, 0x80, None)
tier = k32.CreateFileMappingW(
    file_handle, None, PAGE_READWRITE,
    reg_bytes >> 32, reg_bytes & 0xFFFFFFFF, None,
)
view = k32.MapViewOfFile(tier, FILE_MAP_ALL_ACCESS, 0, 0, reg_bytes)
started = time.perf_counter()
rc = cudart.cudaHostRegister(ctypes.c_void_p(view), reg_bytes, 0)
print(f"[reg] {REG_GIB:.2f} GiB file mapping cudaHostRegister -> {err(rc)} "
      f"({time.perf_counter() - started:.1f} s)")

device_ptr = ctypes.c_void_p()
rc = cudart.cudaHostGetDevicePointer(ctypes.byref(device_ptr), ctypes.c_void_p(view), 0)
print(f"[reg] cudaHostGetDevicePointer -> {err(rc)} 0x{device_ptr.value or 0:x}")
target = view if PTR == "host" else device_ptr.value

source = torch.full((SLICE,), 0xA5, dtype=torch.uint8, device="cuda")
raw = (ctypes.c_ubyte * reg_bytes).from_address(view)
for round_index in range(ROUNDS):
    offset = 0
    while offset < reg_bytes:
        rc = cudart.cudaMemcpy(
            ctypes.c_void_p(target + offset),
            ctypes.c_void_p(source.data_ptr() + (offset % SLICE)),
            SLICE, 4,
        )
        if rc != 0:
            break
        offset += SLICE
    sync = cudart.cudaDeviceSynchronize()
    ok = rc == 0 and sync == 0 and raw[0] == 0xA5 and raw[reg_bytes - 1] == 0xA5
    print(f"[copy/{PTR}] round {round_index}: copied {offset >> 20} MiB, "
          f"rc {err(rc)}, sync {err(sync)}, correct {ok}")
    if rc != 0 or sync != 0 or not ok:
        print(f"[copy/{PTR}] RESULT: FAILED")
        break
else:
    print(f"[copy/{PTR}] RESULT: OK")
