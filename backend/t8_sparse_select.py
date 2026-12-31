"""Opt-in 64-token block selection for one MAGI-2 attention sequence.

Only blocks entirely inside the generated video prefix may be omitted.
The caller supplies the valid, unpadded sequence for a single clip. Optional
block centroids summarize omitted video blocks without changing dense attention.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch


BLOCK = 64
_SCORE_ELEMENTS = 1 << 20  # At most 4 MiB of FP32 scores per normal chunk.
_POOL_ELEMENTS = 8 << 20   # Limit even backends that cast before reduction.


def _layout(n, video_tokens):
    if isinstance(video_tokens, bool) or not isinstance(video_tokens, Integral) or not 0 <= video_tokens <= n:
        raise ValueError("video_tokens must be an integer in [0, N]")
    tiles = (n + BLOCK - 1) // BLOCK
    return tiles, min(int(video_tokens) // BLOCK, max(0, tiles - 1))


def _pool(x, heads):
    """Mean over tokens and sibling GQA heads, with no padding or repeated KV."""
    n, h, d = x.shape
    full, tail = divmod(n, BLOCK)
    group = h // heads
    pooled = torch.empty((full + bool(tail), heads, d), device=x.device, dtype=torch.float32)
    step = max(1, _POOL_ELEMENTS // (BLOCK * h * d))
    for start in range(0, full, step):
        stop = min(start + step, full)
        # Only split dimensions: a strided QKV view stays a view.
        tiles = x[start * BLOCK:stop * BLOCK].unflatten(0, (-1, BLOCK))
        tiles = tiles.unflatten(2, (heads, group))
        torch.mean(tiles, dim=(1, 3), dtype=torch.float32, out=pooled[start:stop])
    if tail:
        last = x[full * BLOCK:].unflatten(1, (heads, group))
        torch.mean(last, dim=(0, 2), dtype=torch.float32, out=pooled[-1])
    return pooled.transpose(0, 1)


@torch.no_grad()
def select_blocks(q, k, video_tokens, sparsity, protected_prefix=0):
    """Return contiguous int32 IDs [Hkv, ceil(N / 64), L] on the input device.

    Always retain the first protected_prefix tokens (e.g. a clean first frame),
    rounded up to full blocks. Of the remaining M eligible video blocks, omit
    floor(M * sparsity), keeping at least one when M > 0. Each query keeps
    its own block. All rows end in the same ordered suffix of protected key
    blocks, including a mixed modality boundary and the final physical tile.
    A zero sparsity request emits every block in original order.
    """
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("Expected Q[N,Hq,D] and K[N,Hkv,D]")
    n, hq, d = q.shape
    heads = k.shape[1]
    if (not hq or not d or not heads or hq % heads or k.shape[0] != n or k.shape[2] != d
            or q.device != k.device or not q.is_floating_point() or not k.is_floating_point()):
        raise ValueError("Expected floating Q/K with matching devices, lengths, dimensions and grouped heads")
    if isinstance(sparsity, bool) or not isinstance(sparsity, Real) or not 0 <= sparsity <= 1:
        raise ValueError("sparsity must be a number in [0, 1]")

    tiles, candidates = _layout(n, video_tokens)
    if (isinstance(protected_prefix, bool) or not isinstance(protected_prefix, Integral)
            or not 0 <= protected_prefix <= video_tokens):
        raise ValueError("protected_prefix must be an integer in [0, video_tokens]")
    # A partial video tile at the end belongs to the suffix already.
    prefix = min(candidates, (int(protected_prefix) + BLOCK - 1) // BLOCK)
    optional = candidates - prefix
    keep = max(1, optional - math.floor(optional * float(sparsity))) if optional else 0
    ids = torch.arange(tiles, dtype=torch.int32, device=q.device)
    if keep == optional:
        return ids.expand(heads, tiles, tiles).contiguous()

    out = torch.empty((heads, tiles, keep + tiles - optional), dtype=torch.int32, device=q.device)
    if prefix:
        out[:, :, :prefix].copy_(ids[:prefix])
    out[:, :, prefix + keep:].copy_(ids[candidates:])
    selected_ids = out[:, :, prefix:prefix + keep]
    # For the one-block budget the video rows are known without scoring.
    if keep == 1:
        selected_ids[:, prefix:candidates, 0].copy_(ids[prefix:candidates])
        query_ranges = ((0, prefix), (candidates, tiles))
    else:
        query_ranges = ((0, tiles),)

    with torch.autocast(device_type=q.device.type, enabled=False):
        # Smooth-K in pooled space. Subtracting a common per-head key mean
        # shifts each row's logits by a constant and preserves their ranking.
        keys = _pool(k[prefix * BLOCK:candidates * BLOCK], heads)
        keys.sub_(keys.mean(dim=1, keepdim=True))
        kt = keys.transpose(1, 2)
        # All loop bounds and offsets are host shape metadata. No device
        # scalars, boolean indexing, nonzero() or per-chunk synchronization.
        step = max(1, _SCORE_ELEMENTS // (heads * optional))
        for first, end in query_ranges:
            if first == end:
                continue
            queries = _pool(q[first * BLOCK:end * BLOCK], heads)
            for start in range(first, end, step):
                stop = min(start + step, end)
                scores = torch.bmm(queries[:, start - first:stop - first], kt)
                scores.nan_to_num_(nan=-math.inf)
                if start < candidates and stop > prefix:
                    # Local row r has global tile start+r. Local column c
                    # has global tile prefix+c. Match the two in place.
                    scores.diagonal(offset=start - prefix, dim1=1, dim2=2).fill_(math.inf)
                selected = scores.topk(keep, dim=-1, sorted=False).indices
                if prefix:
                    selected.add_(prefix)
                selected_ids[:, start:stop].copy_(selected)
                del selected, scores
    return out


def _block_means(x, candidates):
    """Write only complete eligible tiles, in the kernel's head-major layout."""
    _, heads, d = x.shape
    out = torch.empty((heads, candidates, d), device=x.device, dtype=torch.bfloat16)
    step = max(1, _POOL_ELEMENTS // (BLOCK * heads * d))
    for start in range(0, candidates, step):
        stop = min(candidates, start + step)
        src = x[start * BLOCK:stop * BLOCK].unflatten(0, (-1, BLOCK))
        dst = out[:, start:stop].transpose(0, 1)
        if x.dtype == torch.bfloat16:
            # PyTorch accumulates BF16 means in FP32. Write through a view
            # to avoid a separate FP32 result tensor or contiguous transpose.
            torch.mean(src, dim=1, out=dst)
        else:
            dst.copy_(src.mean(dim=1, dtype=torch.float32))
    return out


@torch.no_grad()
def centroids(k, v, indices, video_tokens):
    """Return contiguous BF16 K/V means [Hkv,C,D] and bool omit [Hkv,T,C].

    Pass the valid compact lists returned by select_blocks for this sequence.
    Their protected suffix has length T-C, so only the first C video blocks
    need a mask. Scattering also marks every clean first-frame block exact.
    True marks an eligible video tile absent from an individual query's list.
    The means use the original uncentered keys, in the same basis as attention.
    """
    if (k.ndim != 3 or k.shape != v.shape or not k.shape[1] or not k.shape[2]
            or k.device != v.device or not k.is_floating_point() or not v.is_floating_point()):
        raise ValueError("Expected floating K and V with matching device and shape [N,Hkv,D]")
    n, heads, _ = k.shape
    tiles, candidates = _layout(n, video_tokens)
    if (indices.ndim != 3 or indices.shape[:2] != (heads, tiles) or indices.device != k.device
            or indices.dtype not in (torch.int32, torch.int64) or not tiles - candidates <= indices.shape[2] <= tiles):
        raise ValueError("Expected compact selection indices with a protected suffix for this sequence")
    keep = indices.shape[2] - (tiles - candidates)
    km = _block_means(k, candidates)
    vm = _block_means(v, candidates)
    omit = torch.full((heads, tiles, candidates), keep < candidates, device=k.device, dtype=torch.bool)
    if 0 < keep < candidates:
        selected = indices[..., :keep]
        try:
            omit.scatter_(-1, selected, False)
        except RuntimeError as error:
            # Older torch builds accept only int64 scatter indices. Bound
            # the temporary conversion rather than widening the full list.
            if selected.dtype != torch.int32 or "int64" not in str(error):
                raise
            step = max(1, _SCORE_ELEMENTS // (heads * keep))
            for start in range(0, tiles, step):
                rows = slice(start, start + step)
                omit[:, rows].scatter_(-1, selected[:, rows].long(), False)
    return km, vm, omit
