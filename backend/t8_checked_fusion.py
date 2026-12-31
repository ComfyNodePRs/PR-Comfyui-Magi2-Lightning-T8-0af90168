"""Activation policy for exact-order, runtime-checked mHC and QKV kernels."""
from __future__ import annotations
import os

import torch


def enabled(key, device, triton):
    """Automatic support is deliberately limited to the validated CUDA stack.

    Explicit overrides still use the shape and reference tests in each kernel.
    Never query the CUDA driver during import or for a CPU request.
    """
    switch = os.getenv(key, "auto")
    if triton is None or device.type != "cuda" or torch.version.hip is not None:
        return False
    if switch != "auto":
        return switch == "1" or (key == "MAGI2_T8_QKV" and switch == "torch_rms")
    if (os.name != "nt" or torch.is_grad_enabled() or
            str(torch.__version__).split("+")[0] != "2.13.0" or
            str(getattr(triton, "__version__", "")) != "3.7.1" or
            torch.version.cuda != "13.0"):
        return False
    return torch.cuda.get_device_capability(device) == (12, 0)
