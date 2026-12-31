"""Opt-in grouped pinned-host transfers for disjoint active expert ranges.

Request CUDA's 12.8 driver ABI explicitly. It has a fail-index argument
which is absent from the CUDA 13 default prototype. Fallback callers use
the ordinary torch copies, on the same stream, with the same slab lifetime.
"""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import operator
import os


class _Location(c.Structure):
    _fields_ = [("kind", c.c_int), ("id", c.c_int)]


class _Attributes(c.Structure):
    _fields_ = [("srcAccessOrder", c.c_int), ("source", _Location),
                ("dest", _Location), ("flags", c.c_uint)]


@lru_cache(maxsize=1)
def _entry():
    if os.name != "nt" or c.sizeof(c.c_void_p) != 8 or c.sizeof(_Attributes) != 24:
        return None
    try:
        driver = c.WinDLL("nvcuda.dll", winmode=0x800)  # System32
        get = driver.cuGetProcAddress_v2
    except (AttributeError, OSError):
        return None
    get.argtypes = (c.c_char_p, c.POINTER(c.c_void_p), c.c_int, c.c_uint64, c.POINTER(c.c_int))
    get.restype = c.c_int
    addr = c.c_void_p()
    code = c.c_int(-1)
    status = get(b"cuMemcpyBatchAsync", c.byref(addr), 12080, 1, c.byref(code))
    if status or code.value or not addr.value:
        return None
    ptr = c.POINTER(c.c_size_t)
    proto = c.WINFUNCTYPE(c.c_int, ptr, ptr, ptr, c.c_size_t, c.POINTER(_Attributes),
                          ptr, c.c_size_t, ptr, c.c_void_p)
    func = proto(addr.value)
    func.driver = driver
    return func


def batch(dst, src, regions, start, stream):
    """Enqueue a validated byte-range list. Both slabs live until the ready event."""
    n = len(regions)
    start = operator.index(start)
    if not 0 < n <= 1024 or start < 0:
        return False
    if not (dst.is_cuda and src.device.type == "cpu" and dst.dtype == src.dtype
            and src.element_size() == 1 and src.is_contiguous() and dst.is_contiguous()
            and src.is_pinned() and stream.cuda_stream and dst.device == stream.device):
        return False
    func = _entry()
    if func is None:
        return False
    first = dst.data_ptr() - start
    base = src.data_ptr()
    end = start + dst.numel()
    if end > src.numel():
        raise ValueError("Unexpected MAGI-2 staging window")
    vector = c.c_size_t * n
    d, s, sz = vector(), vector(), vector()
    prev = start
    for i, (a, b) in enumerate(regions):
        a, b = operator.index(a), operator.index(b)
        if not prev <= a < b <= end:
            raise ValueError("Overlapping or out-of-range MAGI-2 transfer")
        d[i], s[i], sz[i] = first + a, base + a, b - a
        prev = b
    spec = _Attributes()
    spec.srcAccessOrder = 1  # CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    idx = c.c_size_t(0)
    failed = c.c_size_t(-1)
    error = func(d, s, sz, n, c.byref(spec), c.byref(idx), 1, c.byref(failed), stream.cuda_stream)
    if error in (1, 801):  # Unsupported argument or feature. Recopy on the same stream.
        return False
    if error:
        raise RuntimeError(f"cuMemcpyBatchAsync returned {error}, range {failed.value}")
    return True
