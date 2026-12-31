"""Optional CPU decoder. Never compile, install or download binaries on import."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import platform
import sys

import torch


@lru_cache(maxsize=1)
def _library():
    if (sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("amd64", "x86_64")
            or os.getenv("MAGI2_T8_NATIVE", "1") == "0"):
        return None
    name = "magi2_t8.dll" if sys.platform == "win32" else "libmagi2_t8.so"
    path = Path(__file__).resolve().parents[1] / "native" / name
    if not path.is_file():
        return None
    try:
        import numpy as np
        core = np._core if hasattr(np, "_core") else np.core
        features = core._multiarray_umath.__cpu_features__
        if not all(features.get(key) for key in ("AVX2", "F16C")):
            return None
        dll = ct.CDLL(str(path))
        dll.t8_convrot.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64]
        dll.t8_convrot.restype = ct.c_int
        dll.t8_gguf.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int]
        dll.t8_gguf.restype = ct.c_int
        return dll
    except (AttributeError, OSError):
        return None


def convrot(packed, scales):
    if (packed.device.type != "cpu" or scales.device.type != "cpu" or
            packed.dtype != torch.int8 or scales.dtype != torch.float32 or packed.ndim not in (2, 3)
            or scales.shape != packed.shape[:-1] or not packed.numel() or not packed.is_contiguous()
            or not scales.is_contiguous() or scales.requires_grad or scales.is_neg() or packed.is_neg()):
        return None
    dll = _library()
    if dll is None:
        return None
    cols = packed.shape[-1] * 2
    out = torch.empty((*packed.shape[:-1], cols), dtype=torch.bfloat16, device="cpu")
    rc = dll.t8_convrot(packed.data_ptr(), scales.data_ptr(), out.data_ptr(), scales.numel(), cols)
    return out if rc == 0 else None


_QUANTS = {"Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256), "Q8_0": (34, 32)}


def gguf_into(raw, kind, out):
    """Only pass a validated integral number of GGML blocks to the native reader."""
    import numpy as np
    if (kind not in _QUANTS or out.device.type != "cpu" or out.dtype != torch.bfloat16
            or not out.is_contiguous() or out.requires_grad or out.is_neg()
            or not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or not raw.flags.c_contiguous):
        return False
    stride, width = _QUANTS[kind]
    count, tail = divmod(raw.nbytes, stride)
    if not count or tail or count * width != out.numel():
        return False
    if raw.ctypes.data < out.data_ptr() + out.nbytes and out.data_ptr() < raw.ctypes.data + raw.nbytes:
        return False
    dll = _library()
    return dll is not None and dll.t8_gguf(raw.ctypes.data, out.data_ptr(), count, stride) == 0
