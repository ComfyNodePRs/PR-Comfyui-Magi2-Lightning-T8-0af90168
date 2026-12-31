"""Noncausal 64-token block attention for MAGI-2's grouped query heads."""
import logging

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_failed = set()
_BLOCK = 64


if triton is not None:
    @triton.jit
    def _sparse_attention(Q, K, V, Sinks, Indices, Out, length, tiles, budget,
                          HQ: tl.constexpr, HK: tl.constexpr, DIM: tl.constexpr,
                          WIDTH: tl.constexpr, Kmean=None, Vmean=None, Omit=None,
                          centers=0, WITH_CENTERS: tl.constexpr = False):
        # Neighboring query heads reuse the same compact index list and KV data.
        pid = tl.program_id(0)
        block = pid // HQ
        h = pid % HQ
        g = h // (HQ // HK)
        rows = block * 64 + tl.arange(0, 64)
        cols = tl.arange(0, WIDTH)
        qmask = (rows[:, None] < length) & (cols[None, :] < DIM)
        # Long clips can cross the 2^31-element boundary even at batch size one.
        qo = (rows.to(tl.int64) * HQ + h)[:, None] * DIM + cols[None, :]
        query = tl.load(Q + qo, mask=qmask, other=0.0)
        selected = Indices + (g.to(tl.int64) * tiles + block) * budget
        # The learned sink is a single extra logit with an all-zero value.
        # It contributes one unit of initial mass and no numerator.
        peak = tl.full((64,), 0.0, tl.float32) + tl.load(Sinks + h) * 1.4426950408889634
        mass = tl.full((64,), 1.0, tl.float32)
        acc = tl.zeros((64, WIDTH), tl.float32)
        for j in range(0, budget):
            tile = tl.load(selected + j)
            tile = tl.where((tile >= 0) & (tile < tiles), tile, tiles)
            kvrows = tile * 64 + tl.arange(0, 64)
            valid = kvrows < length
            kmask = valid[:, None] & (cols[None, :] < DIM)
            ko = (kvrows.to(tl.int64) * HK + g)[:, None] * DIM + cols[None, :]
            keys = tl.load(K + ko, mask=kmask, other=0.0)
            values = tl.load(V + ko, mask=kmask, other=0.0)
            scores = tl.dot(query, tl.trans(keys)) * (1.4426950408889634 * (DIM ** -0.5))
            scores = tl.where(valid[None, :], scores, -float("inf"))
            next_peak = tl.maximum(peak, tl.max(scores, axis=1))
            alpha = tl.where(peak == next_peak, 1.0, tl.exp2(peak - next_peak))
            p = tl.exp2(scores - next_peak[:, None])
            mass = mass * alpha + tl.sum(p, axis=1)
            acc = tl.dot(p.to(values.dtype), values, acc * alpha[:, None])
            peak = next_peak
        if WITH_CENTERS:
            # A centroid summarizes one complete 64-token video tile. Its
            # multiplicity is a log2(64) bonus, applied before normalization.
            # The selector leaves exact tiles false in Omit and excludes
            # protected suffix blocks entirely from this table.
            omitted = Omit + (g.to(tl.int64) * tiles + block) * centers
            for start in range(0, centers, 64):
                ids = start + tl.arange(0, 64)
                take = tl.load(omitted + ids, mask=ids < centers, other=0) != 0
                off = (g.to(tl.int64) * centers + ids)[:, None] * DIM + cols[None, :]
                mask = take[:, None] & (cols[None, :] < DIM)
                key_mean = tl.load(Kmean + off, mask=mask, other=0.0)
                val_mean = tl.load(Vmean + off, mask=mask, other=0.0)
                logits = tl.dot(query, tl.trans(key_mean)) * (1.4426950408889634 * (DIM ** -0.5))
                logits = tl.where(take[None, :], logits + 6.0, -float("inf"))
                peak_new = tl.maximum(peak, tl.max(logits, axis=1))
                decay = tl.where(peak == peak_new, 1.0, tl.exp2(peak - peak_new))
                prob = tl.exp2(logits - peak_new[:, None])
                mass = mass * decay + tl.sum(prob, axis=1)
                acc = tl.dot(prob.to(val_mean.dtype), val_mean, acc * decay[:, None])
                peak = peak_new
        # A CTA consumes its entire query tile before writing the result, so
        # in-place output never affects a different tile's query.
        tl.store(Out + qo, acc / mass[:, None], mask=qmask)


def _compatible(q, k, v, sinks, indices, out, centroids=None):
    if (q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape != out.shape
            or indices.ndim != 3 or indices.dtype != torch.int32 or sinks.dtype != torch.float32
            or any(x.dtype != torch.bfloat16 for x in (q, k, v, out))):
        return False
    n, heads, dim = q.shape
    groups = k.shape[1]
    tiles = (n + _BLOCK - 1) // _BLOCK
    if (not 0 < n < 2**31 - 2 * _BLOCK or not 0 < dim <= 128 or not heads or not groups
            or heads % groups or heads * tiles >= 2**31 or k.shape != (n, groups, dim)
            or sinks.shape != (heads,) or indices.shape[:2] != (groups, tiles)
            or not 0 < indices.shape[2] <= tiles):
        return False
    readonly = (k, v, sinks, indices)
    if centroids is not None:
        if (not isinstance(centroids, tuple) or len(centroids) != 3
                or not all(isinstance(t, torch.Tensor) for t in centroids)):
            return False
        key, value, omit = centroids
        if (key.ndim != 3 or key.shape[1] > n // _BLOCK or key.shape != (groups, key.shape[1], dim)
                or value.shape != key.shape or omit.shape != (groups, tiles, key.shape[1])
                or key.dtype != q.dtype or value.dtype != q.dtype or omit.dtype != torch.bool):
            return False
        readonly += centroids
    if any(t.device != q.device or not t.is_contiguous() or t.requires_grad
           for t in (q, out, *readonly)):
        return False
    # Only an exact alias is safe. In particular reject shifted overlapping
    # views and writes that would invalidate another CTA's shared KV reads.
    dst = out.untyped_storage().data_ptr()
    if dst == q.untyped_storage().data_ptr() and q.data_ptr() != out.data_ptr():
        return False
    return all(dst != t.untyped_storage().data_ptr() for t in readonly)


def try_sparse(q, k, v, sinks, indices, out, centroids=None):
    """Consume the valid prefix only. Return False to request a fallback.

    Q and Out are BF16 [N,Hq,D], K and V are BF16 [N,Hkv,D], sinks are FP32
    [Hq]. For each KV group and query tile the caller supplies L distinct
    in-range block numbers in contiguous int32 [Hkv,ceil(N/64),L]. The caller
    owns index selection and any padding outside this prefix. Optional
    (Kmean,Vmean,omit) supplies BF16 [Hkv,C,D] means from uncentered full
    video blocks and a bool [Hkv,ceil(N/64),C] mask true only for omissions.
    """
    if (triton is None or not q.is_cuda or torch.version.hip
            or not _compatible(q, k, v, sinks, indices, out, centroids)):
        return False
    n, heads, dim = q.shape
    groups, tiles, budget = indices.shape
    centers = 0 if centroids is None else centroids[0].shape[1]
    signature = (q.device, heads, groups, dim, bool(centers))
    if signature in _failed or torch.cuda.get_device_capability(q.device)[0] < 8:
        return False
    width = max(16, triton.next_power_of_2(dim))
    try:
        with torch.cuda.device(q.device):
            extra = ()
            if centers:
                key, value, omit = centroids
                extra = (key, value, omit.view(torch.uint8), centers, True)
            # Two FP32 accumulation loops at D=128 exceed the register
            # budget with 4 warps on SM86/120. Leave the original path intact.
            warps = 8 if centers and width == 128 else 4
            _sparse_attention[(heads * tiles,)](
                q, k, v, sinks, indices, out, n, tiles, budget, heads, groups, dim, width, *extra,
                num_warps=warps, num_stages=2,
            )
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed.add(signature)
        _log.warning("T8 sparse attention unavailable for %s, requesting fallback. %s", signature, exc)
        return False
