"""Fuse clamped SwiGLU with FITQ's signed block rotation, preserving BF16 rounding."""
from __future__ import annotations
import logging

import torch
from . import t8_checked_fusion
from .grouped import triton, can_use_triton_swiglu
from .t8_fitq_mm import note

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _gate(P, S, Y, K: tl.constexpr, R: tl.constexpr, LOG: tl.constexpr):
        pos = tl.program_id(0)*R + tl.arange(0, R)
        col = pos % K
        src = pos + pos//K*K
        gate = tl.load(P + src).to(tl.float32)
        up = tl.load(P + src + K).to(tl.float32)
        signs = tl.load(S + col//32).to(tl.uint32)
        neg = (signs >> (col % 32)) & 1
        gate = tl.minimum(gate, 7.)
        up = tl.clamp(up, -7., 7.)
        mid = (gate * tl.sigmoid(1.702*gate) * (up+1.)).to(tl.bfloat16)
        x = mid.to(tl.float32) * tl.where(neg == 0, 1., -1.)
        for s in tl.static_range(LOG):
            y = tl.reshape(x, (R//(2 << s), 2, 1 << s))
            a, b = tl.split(tl.permute(y, (0, 2, 1)))
            x = tl.reshape(tl.permute(tl.join(a+b, a-b), (0, 2, 1)), (R,))
        tl.store(Y + pos, x * (R**-0.5))


_verified = set()
_failed = set()
KEY = "MAGI2_T8_FITQ_GATE"

def enabled(device, options):
    return (options.fast_grouped_mm and options.int4_kernel != "unpack"
            and t8_checked_fusion.enabled(KEY, device, triton)
            and can_use_triton_swiglu(device))

def compatible(x, sign, block):
    return (x.ndim == 2 and x.size(1) == 4096 and 0 < x.numel() < 2**31
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and not (torch.is_grad_enabled() and x.requires_grad)
            and sign.ndim == 1 and sign.numel() == 64 and sign.is_contiguous()
            and sign.dtype == torch.int32 and x.device == sign.device
            and block in (512, 1024))

def _launch(x, sign, block):
    out = x.new_empty((len(x), 2048))
    with torch.cuda.device(x.device):
        _gate[(out.numel()//block,)](x, sign, out, 2048, block, block.bit_length()-1,
                                     num_warps=1)
    return out

def apply(x, sign, block):
    """Precondition: enabled() for this batch. None selects the original pair."""
    if not x.is_cuda or not compatible(x, sign, block):
        return None
    key = (x.device, block, x.data_ptr() % 16, sign.data_ptr() % 16,
           torch.are_deterministic_algorithms_enabled())
    if key in _failed:
        return None
    try:
        result = _launch(x, sign, block)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if not type(exc).__module__.startswith("triton."):
            raise
        _failed.add(key)
        note("fitq_gate_fallbacks")
        logging.getLogger(__name__).warning("Using separate FITQ activation and rotation: %s", exc)
        return None
    if key not in _verified:
        from .grouped import swiglu7
        from .t8_fitq_codec import rotate
        ref = rotate(swiglu7(x[:128]), sign, block)
        if not torch.equal(result[:len(ref)].view(torch.int16), ref.view(torch.int16)):
            _failed.add(key)
            note("fitq_gate_fallbacks")
            logging.getLogger(__name__).warning("FITQ fused activation differed, using separate operators")
            return None
        _verified.add(key)
    note("fitq_gate_fused_calls")
    return result
