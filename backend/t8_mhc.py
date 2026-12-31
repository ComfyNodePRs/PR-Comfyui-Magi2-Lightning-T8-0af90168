"""Optional exact-order 4x4 mHC normalization. Keep the original softmax."""
import logging
import torch
from .t8_checked_fusion import enabled

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_checked = set()
_disabled = set()


if triton is not None:
    @triton.jit
    def _sinkhorn4(P, Out, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        col = tl.arange(0, 4)
        ix = row[:, None, None]*16 + col[None, :, None]*4 + col[None, None, :]
        valid = row[:, None, None] < N
        m = tl.load(P+ix, valid, 0.) + 1.e-12
        for _ in tl.range(0, 20, num_stages=1, loop_unroll_factor=1):
            # Reproduce the two different reduction trees used by torch.sum.
            ac, bd = tl.split(tl.reshape(tl.permute(m, (0, 2, 1)), (BLOCK, 4, 2, 2)))
            a, c = tl.split(ac)
            b, d = tl.split(bd)
            down = (((a+b)+c)+d) + 1.e-12
            v = tl.div_rn(m, tl.broadcast_to(down[:, None, :], BLOCK, 4, 4))
            ac, bd = tl.split(tl.reshape(v, (BLOCK, 4, 2, 2)))
            a, c = tl.split(ac)
            b, d = tl.split(bd)
            across = ((a+c)+(b+d)) + 1.e-12
            m = tl.div_rn(v, tl.broadcast_to(across[:, :, None], BLOCK, 4, 4))
        tl.store(Out+ix, m, valid)


def _launch(prob, out):
    n = len(prob)
    _sinkhorn4[(triton.cdiv(n, 64),)](prob, out, n, 64, num_warps=2, enable_fp_fusion=False)


def _checked_write(key, prob, out, reference):
    """A new device, shape or type requires both FP32 and final agreement."""
    if key not in _checked:
        check = torch.empty_like(prob)
        _launch(prob, check)
        expected = reference()
        if not torch.equal(check, expected):
            return False
        _launch(prob, out)
        if not torch.equal(out, expected.to(out.dtype)):
            return False
        _checked.add(key)
    else:
        _launch(prob, out)
    return True


def try_normalize(branch, logits, out):
    if (triton is None or not logits.is_cuda or torch.version.hip is not None
            or logits.dtype != torch.float32 or out.dtype not in (torch.float32, torch.bfloat16)
            or logits.device != out.device or logits.ndim != 3 or tuple(logits.shape[1:]) != (4, 4)
            or logits.shape != out.shape or not (0 < len(logits) <= 16384)
            or not logits.is_contiguous() or not out.is_contiguous()
            or getattr(branch, "SINKHORN_ITERS", 0) != 20 or getattr(branch, "EPS", None) != 1.e-12
            or not enabled("MAGI2_T8_MHC", logits.device, triton)):
        return False
    dev = logits.device
    if dev in _disabled:
        return False
    try:
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return False
            key = (dev, len(logits), out.dtype, torch.are_deterministic_algorithms_enabled())
            prob = torch.softmax(logits, dim=-1)
            if _checked_write(key, prob, out, lambda:branch.sinkhorn(logits)):
                return True
            _log.warning("MAGI-2 mHC self-check differed on %s. Using torch for this device.", dev)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _log.warning("MAGI-2 mHC fusion unavailable on %s. Using torch. %s", dev, exc)
    _disabled.add(dev)
    return False
