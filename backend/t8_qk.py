"""Optional MAGI-2 INT8 QK / BF16 PV attention for CUDA.

Call try_int8 with the same tensors as backend.t8_sparse_kernel.try_sparse.
Only selected QK products are quantized. The tile scale is shared by 64
tokens of one head. KV groups share the preprocessed keys across queries.
No [N,Hq,D] query copy or [N,N] logits are materialized.
"""
import logging

import torch

from .t8_sparse_kernel import _compatible

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_failed = set()


if triton is not None:
    @triton.jit
    def _key_sums(K, Partial, length, channels: tl.constexpr):
        # Explicit partial reduction keeps the FP32 scratch at 1/128 of K
        # (in elements), even if torch.mean would promote the whole input.
        pid = tl.program_id(0)
        chunks: tl.constexpr = (channels + 63) // 64
        batch = pid // chunks
        cols = (pid % chunks) * 64 + tl.arange(0, 64)
        rows = batch * 128 + tl.arange(0, 128)
        offset = rows.to(tl.int64)[:, None] * channels + cols[None, :]
        valid = (rows[:, None] < length) & (cols[None, :] < channels)
        x = tl.load(K + offset, mask=valid, other=0.0).to(tl.float32)
        dest = batch.to(tl.int64) * channels + cols
        tl.store(Partial + dest, tl.sum(x, axis=0), mask=cols < channels)

    @triton.jit
    def _quantize(x):
        # Symmetric round-to-nearest, ties away from zero. The positive
        # floor covers all-zero tiles and zero residuals after smoothing.
        amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1.0e-30)
        scaled = x * (127.0 / amax)
        code = (scaled + tl.where(x >= 0.0, 0.5, -0.5)).to(tl.int8)
        return code, amax * (1.0 / 127.0)

    @triton.jit
    def _pack_keys(K, Mean, Packed, Scale, length, HK: tl.constexpr,
                   DIM: tl.constexpr, WIDTH: tl.constexpr):
        pid = tl.program_id(0)
        group = pid % HK
        rows = (pid // HK) * 64 + tl.arange(0, 64)
        cols = tl.arange(0, WIDTH)
        offset = (rows.to(tl.int64) * HK + group)[:, None] * DIM + cols[None, :]
        mask = (rows[:, None] < length) & (cols[None, :] < DIM)
        x = tl.load(K + offset, mask=mask, other=0.0).to(tl.float32)
        mu = tl.load(Mean + group * DIM + cols, mask=cols < DIM, other=0.0)
        # Never let the fictitious tail contribute a large -mu residual.
        centered = tl.where(mask, x - mu[None, :], 0.0)
        code, scale = _quantize(centered)
        dest = (pid.to(tl.int64) * 64 + tl.arange(0, 64))[:, None] * WIDTH + cols[None, :]
        tl.store(Packed + dest, code)
        tl.store(Scale + pid, scale)

    @triton.jit
    def _update(peak, mass, acc, scores, values):
        new_peak = tl.maximum(peak, tl.max(scores, axis=1))
        decay = tl.where(peak == new_peak, 1.0, tl.exp2(peak - new_peak))
        p = tl.exp2(scores - new_peak[:, None])
        mass = mass * decay + tl.sum(p, axis=1)
        acc = tl.dot(p.to(values.dtype), values, acc * decay[:, None])
        return new_peak, mass, acc

    @triton.jit
    def _attend(Q, Packed, Scale, Mean, V, Sinks, Indices, Out,
                length, tiles, budget, HQ: tl.constexpr, HK: tl.constexpr,
                DIM: tl.constexpr, WIDTH: tl.constexpr,
                Kmean=None, Vmean=None, Omit=None, centers=0,
                WITH_CENTERS: tl.constexpr = False, DENSE: tl.constexpr = False):
        pid = tl.program_id(0)
        block = pid // HQ
        head = pid % HQ
        group = head // (HQ // HK)
        idx = group.to(tl.int64) * tiles + block
        rows = block * 64 + tl.arange(0, 64)
        cols = tl.arange(0, WIDTH)
        qo = (rows.to(tl.int64) * HQ + head)[:, None] * DIM + cols[None, :]
        qmask = (rows[:, None] < length) & (cols[None, :] < DIM)
        query = tl.load(Q + qo, mask=qmask, other=0.0)
        beta: tl.constexpr = 1.4426950408889634 * (DIM ** -0.5)

        # Begin in the original logit basis. A learned sink has zero value.
        peak = tl.full((64,), 0.0, tl.float32) + tl.load(Sinks + head) * 1.4426950408889634
        mass = tl.full((64,), 1.0, tl.float32)
        acc = tl.zeros((64, WIDTH), tl.float32)
        if WITH_CENTERS:
            omitted = Omit + idx * centers
            for start in range(0, centers, 64):
                ids = start + tl.arange(0, 64)
                take = tl.load(omitted + ids, mask=ids < centers, other=0) != 0
                off = (group.to(tl.int64) * centers + ids)[:, None] * DIM + cols[None, :]
                mask = take[:, None] & (cols[None, :] < DIM)
                kc = tl.load(Kmean + off, mask=mask, other=0.0)
                vc = tl.load(Vmean + off, mask=mask, other=0.0)
                # One omitted centroid stands in for exactly 64 tokens.
                raw = tl.dot(query, tl.trans(kc)) * beta
                logits = tl.where(take[None, :], raw + 6.0, -float("inf"))
                peak, mass, acc = _update(peak, mass, acc, logits, vc)

        # All remaining logits use K - mu. Move the accumulated sink and
        # centroid log-sum-exp into this basis once per row. Both mass and
        # acc are relative to peak, so only peak itself needs to shift.
        mu = tl.load(Mean + group * DIM + cols, mask=cols < DIM, other=0.0)
        qfp = query.to(tl.float32)
        peak -= tl.sum(qfp * mu[None, :], axis=1) * beta
        q8, qs = _quantize(qfp)
        mult = qs * beta
        for j in range(0, budget):
            if DENSE:
                tile = j
            else:
                tile = tl.load(Indices + idx * budget + j)
            ok = (tile >= 0) & (tile < tiles)
            tile = tl.where(ok, tile, 0)
            key_id = tile.to(tl.int64) * HK + group
            ko = (key_id * 64 + tl.arange(0, 64))[:, None] * WIDTH + cols[None, :]
            k8 = tl.load(Packed + ko)
            ks = tl.load(Scale + key_id)
            tokens = tile * 64 + tl.arange(0, 64)
            valid = ok & (tokens < length)
            vo = (tokens.to(tl.int64) * HK + group)[:, None] * DIM + cols[None, :]
            vals = tl.load(V + vo, mask=valid[:, None] & (cols[None, :] < DIM), other=0.0)
            dot = tl.dot(q8, tl.trans(k8), out_dtype=tl.int32)
            scores = tl.where(valid[None, :], dot.to(tl.float32) * (ks * mult), -float("inf"))
            peak, mass, acc = _update(peak, mass, acc, scores, vals)
        tl.store(Out + qo, acc / mass[:, None], mask=qmask)


def _launch(q, k, v, sinks, indices, out, centroids, dense=False):
    n, heads, dim = q.shape
    groups, tiles, budget = indices.shape
    if dense:
        budget = tiles
    width = max(32, triton.next_power_of_2(dim))
    chunks = triton.cdiv(n, 128)
    partial = torch.empty((chunks, groups, dim), dtype=torch.float32, device=k.device)
    _key_sums[(chunks * triton.cdiv(groups * dim, 64),)](
        k, partial, n, groups * dim, num_warps=4, num_stages=1)
    mean = partial.sum(dim=0).div_(n)
    del partial
    packed = torch.empty((tiles, groups, 64, width), dtype=torch.int8, device=k.device)
    scales = torch.empty((tiles, groups), dtype=torch.float32, device=k.device)
    _pack_keys[(groups * tiles,)](k, mean, packed, scales, n, groups, dim, width,
                                 num_warps=4, num_stages=1)
    extra = ()
    if centroids is not None and centroids[0].shape[1]:
        key, value, omit = centroids
        extra = (key, value, omit.view(torch.uint8), key.shape[1], True)
    warps = 8 if extra and width == 128 else 4
    _attend[(heads * tiles,)](
        q, packed, scales, mean, v, sinks, indices, out, n, tiles, budget,
        heads, groups, dim, width, *extra, DENSE=dense, num_warps=warps, num_stages=2)


def try_int8(q, k, v, sinks, indices, out, centroids=None):
    """Write BF16 attention to out (may equal q), or return False for fallback.

    Inputs match try_sparse. Keys and values are [N,Hkv,D], queries [N,Hq,D].
    Sinks are FP32 [Hq]. Each group and query tile supplies a compact list
    of distinct int32 key tile IDs. None visits all tiles without a quadratic
    index allocation. Optional centroids contain raw BF16
    block means and the boolean mask of omitted full video blocks.
    """
    if triton is None or not q.is_cuda or torch.version.hip:
        return False
    dense = indices is None
    if dense:
        if centroids is not None or k.ndim != 3 or q.ndim != 3:
            return False
        # Compatibility checks expect a tensor. The dense specialization
        # never loads these linear-sized placeholders.
        indices = torch.empty((k.shape[1], (len(q)+63)//64, 1), dtype=torch.int32, device=q.device)
    if not _compatible(q, k, v, sinks, indices, out, centroids):
        return False
    signature = (q.device, q.shape[1], k.shape[1], q.shape[2], dense,
                 centroids is not None and centroids[0].shape[1] > 0)
    if signature in _failed or torch.cuda.get_device_capability(q.device)[0] < 8:
        return False
    try:
        with torch.cuda.device(q.device):
            _launch(q, k, v, sinks, indices, out, centroids, dense)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed.add(signature)
        _log.warning("Experimental MAGI-2 INT8 attention unavailable for %s. %s", signature, exc)
        return False
