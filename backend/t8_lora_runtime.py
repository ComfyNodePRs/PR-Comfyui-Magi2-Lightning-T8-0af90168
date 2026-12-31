"""Sample-local LoRA branches for MAGI-2 streaming projections."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from .weights import rotate
from .t8_lora_transfer import Transfer


_ACTIVE = ContextVar("magi2_loras", default=None)


@contextmanager
def use_loras(patches, stats=None):
    """Bind checked CPU (A, B, scale) tuples for this sample only.

    The caller has already included alpha/rank in scale. The prepared
    factors remain on the host, separate from the persistent weight cache.
    """
    if stats is not None:
        stats["lora_projections"] = 0
    token = _ACTIVE.set((patches, {}, stats, Transfer(stats)) if patches else None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def projection_lora(key, rotated, x):
    """Return a short-lived branch for one projection, reused across its chunks."""
    active = _ACTIVE.get()
    if active is None:
        return None
    patches, prepared, stats, transfer = active
    entries = patches.get(key)
    if not entries:
        return None

    # With ConvRot, the base GEMM consumes u = x R. Orthogonality gives
    # u (A R)^T = x A^T, including already rotated and fused SwiGLU inputs.
    # Transform the small A matrix once per sample, without touching B or W.
    cache_key = (key, rotated, x.dtype)
    if cache_key not in prepared:
        items = tuple(
            ((rotate(a.float()) if rotated else a).to(x.dtype), b.to(x.dtype), scale)
            for a, b, scale in entries if scale != 0
        )
        prepared[cache_key] = transfer.prepare(items, x.device)
    if not prepared[cache_key]:
        return None
    # Device copies live only as long as the active projection. Keeping all
    # layers on the GPU would bypass the streaming model's memory budget.
    factors = transfer.fetch(prepared[cache_key], x.device)

    def add(u, dst, kind=0):
        if not len(u):
            return
        width = dst.shape[1]
        for a, b, scale in factors:
            # Flattened modality banks share A and stack B's output rows.
            # Three-dimensional pairs have independent factors per modality.
            left = a[kind] if a.ndim == 3 else a
            right = b[kind] if b.ndim == 3 else b.narrow(0, kind * width, width)
            dst.addmm_(F.linear(u, left), right.T, alpha=scale)
            if stats is not None:
                stats["lora_projections"] += 1

    return add
