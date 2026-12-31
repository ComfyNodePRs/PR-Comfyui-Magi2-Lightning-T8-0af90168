"""T8 MAGI-2 expert GEMM for ConvRot INT4 banks.

The input is already rotated and sorted by expert. Decode only a tile of
the packed weights inside the dot-product loop. Share the routing table with
the gate/up and down projections in backend.grouped.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import logging

import torch

from .grouped import grouped_mm, prepare_groups, triton
from .t8_checked_fusion import enabled as _checked_kernel

log = logging.getLogger(__name__)
_failed_devices = set()
_profile = ContextVar("magi2_t8_int4", default=None)


@contextmanager
def profile_fusion(metrics):
    """Count successful launches in this sample only, excluding failed dispatches."""
    counts = {"fused_int4_calls": 0, "deferred_scale_calls": 0, "fallback_calls": 0,
              "w4a8_calls": 0, "w4a8_fallbacks": 0,
              "dual8_calls": 0, "dual8_fallbacks": 0,
              "aligned_heads": 0,"aligned_stream_heads": 0,"aligned_int4_calls":0}
    token = _profile.set(counts if metrics is not None else None)
    try:
        yield
    finally:
        _profile.reset(token)
        if metrics is not None:
            metrics.update(counts)


def record_fused_op(name):
    counts = _profile.get()
    if counts is not None:
        key = name + "_calls"
        counts[key] = counts.get(key, 0) + 1


def record_aligned(buffer, streaming=False):
    """Count allocated accumulators, not the requested mode or an estimate."""
    counts = _profile.get()
    if counts is not None:
        counts["aligned_heads"] += 1
        counts["aligned_stream_heads"] += int(streaming)
    return buffer


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _expert_w4_kernel(X, Packed, Scale, Tiles, Y, tile_count,
                          N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          SCALE_AFTER_DOT: tl.constexpr, ALIGNED: tl.constexpr=False):
        # Traverse a few adjacent row tiles at a time for L2 weight reuse.
        pid = tl.program_id(0)
        band_size = (N // BN) * 4
        first = (pid // band_size) * 4
        height = tl.minimum(tile_count - first, 4)
        idx = first + (pid % band_size) % height
        col_tile = (pid % band_size) // height
        begin = tl.load(Tiles + idx * 3)
        stop = tl.load(Tiles + idx * 3 + 1)
        expert = tl.load(Tiles + idx * 3 + 2)
        rows = begin + tl.arange(0, BM)
        cols = col_tile * BN + tl.arange(0, BN)
        weight_rows = expert * N + cols
        scales = tl.load(Scale + weight_rows)
        a_ptrs = X + rows[:, None] * K + tl.arange(0, BK)[None, :]
        b_ptrs = Packed + weight_rows[:, None] * (K // 2) + tl.arange(0, BK // 2)[None, :]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(0, K // BK):
            a = tl.load(a_ptrs, mask=rows[:, None] < stop, other=0.0)
            # Signed storage makes arithmetic right shift recover the odd columns.
            codes = tl.load(b_ptrs).to(tl.int32)
            even = ((codes & 15) ^ 8) - 8
            odd = codes >> 4
            if SCALE_AFTER_DOT:
                b = tl.interleave(even.to(tl.bfloat16), odd.to(tl.bfloat16))
            else:
                # Keep the original BF16 rounding point of unpack() + grouped_mm().
                b = tl.interleave((even * scales[:, None]).to(tl.bfloat16),
                                  (odd * scales[:, None]).to(tl.bfloat16))
                if ALIGNED:
                    # A layout boundary after unpacking matters. Triton can
                    # propagate INT4 packing to the BF16 dot and visit K in
                    # wider groups. Keep the same BF16 lane order as the
                    # separately unpacked expert, without expanding its bank.
                    b = tl.gather(b,tl.broadcast_to(tl.arange(0,BK)[None,:],BN,BK),axis=1)
            acc = tl.dot(a, tl.trans(b), acc)
            a_ptrs += BK
            b_ptrs += BK // 2
        if SCALE_AFTER_DOT:
            acc = acc * scales[None, :]
        tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=rows[:, None] < stop)


def can_use_int4_grouped_mm(device, data):
    """Check a (packed, scale) expert batch without allocating scratch."""
    device = torch.device(device)
    if triton is None or device.type != "cuda" or torch.version.hip or len(data) != 2:
        return False
    q, scale = data
    if (q.ndim != 3 or q.dtype != torch.int8 or scale.dtype != torch.float32
            or q.device != device or scale.device != device or device in _failed_devices
            or not q.is_contiguous() or not scale.is_contiguous() or scale.requires_grad
            or scale.shape not in (q.shape[:-1], (*q.shape[:-1], 1))):
        return False
    return (0 < q.numel() < 2**31 and q.shape[1] % 128 == 0 and q.shape[2] % 32 == 0
            and torch.cuda.get_device_capability(device)[0] >= 8)


def _aligned_tiles(groups, n, k):
    """Choose a tile for the two MAGI-2 expert projections only.

    Gate/up and down share the *row* table. A caller may have used the
    original table before this projection, so never mutate its tile size.
    No weight, activation, K blocking or accumulation order changes.
    """
    e = len(groups.counts)
    if not e or (n, k) not in ((4096, 512), (512, 2048)) or groups.rows <= 32*e:
        return groups, 128
    bm = 32 if groups.rows <= 56*e else (128 if groups.rows >= 448*e else 64)
    if (groups.rows + bm) * max(n, k) >= 2**31:
        return groups, 128
    if groups.bm != bm:
        tilemap = getattr(groups, "_t8_aligned_map", None)
        if tilemap is None or tilemap.bm != bm:
            tilemap = prepare_groups(groups.counts)
            tilemap.bm = bm
            groups._t8_aligned_map = tilemap
        groups = tilemap
    return groups, (128 if bm == 32 and n == 4096 else 64)


def _launch(x, q, scale, groups, scale_after_dot, aligned=False):
    n, k = q.shape[1], x.shape[1]
    bn = 128
    initial = groups
    if (aligned and not scale_after_dot and groups.rows > 32 * len(groups.counts)
            and _checked_kernel("MAGI2_T8_W4_TILES", x.device, triton)):
        groups, bn = _aligned_tiles(groups, n, k)
    with torch.cuda.device(x.device):
        tiles = groups.device_table(x.device)
        out = x.new_empty((len(x), n))
        _expert_w4_kernel[(len(tiles) * (n // bn),)](
            x, q, scale, tiles, out, len(tiles), n, k, groups.bm, bn, 64,
            scale_after_dot, aligned, num_warps=4, num_stages=3,
        )
        if bn == 64 or groups is not initial:
            record_fused_op("expert_tiles")
    return out


def grouped_mm_int4(x, q, scale, counts, *, fast=True, scale_after_dot=False, int8_inputs=False, dual8=False,
                    aligned=False):
    """Project [M,K] rows with [E,N,K/2] signed bytes and [E,N] FP32 scales.

    scale_after_dot=True is an optional approximation that defers scaling
    until after FP32 accumulation. Portable execution uses the original
    BF16 weight rounding regardless of this setting. int8_inputs is an
    independent opt-in with its own signed activation quantization. dual8
    additionally keeps a separate low part of each activation.
    """
    if aligned and (scale_after_dot or int8_inputs or dual8):
        raise ValueError("Aligned INT4 requires BF16 activations and pre-dot scaling")
    if dual8 and (scale_after_dot or int8_inputs):
        raise ValueError("Choose one MAGI-2 activation projection at a time")
    if x.ndim != 2 or q.ndim != 3 or not x.shape[1] or x.shape[1] != q.shape[2] * 2:
        raise ValueError(f"Expected x[M,K] and q[E,N,K/2], got {x.shape} and {q.shape}")
    if q.dtype != torch.int8 or scale.dtype != torch.float32 or not x.is_floating_point():
        raise ValueError("Expected floating inputs, packed int8 weights and float32 scales")
    if scale.shape not in (q.shape[:-1], (*q.shape[:-1], 1)):
        raise ValueError(f"Expected one scale per expert output row, got {scale.shape} for {q.shape}")
    if x.device != q.device or x.device != scale.device:
        raise ValueError("INT4 inputs, weights and scales must share a device")
    groups = prepare_groups(counts)
    if len(groups.counts) != q.shape[0] or groups.rows != len(x):
        raise ValueError("Expected one count per expert summing to the number of input rows")
    if not len(x) or not q.shape[1]:
        return x.new_empty((len(x), q.shape[1]))
    metrics = _profile.get()
    path = "dual8" if dual8 else "w4a8"
    if (int8_inputs or dual8) and metrics is not None:
        metrics[path+"_fallbacks"] += 1
    if (fast and x.dtype == torch.bfloat16 and x.is_contiguous()
            and (not aligned or (triton is not None and hasattr(tl,"gather")))
            and not (torch.is_grad_enabled() and x.requires_grad)
            and (len(x) + groups.bm) * max(x.shape[1], q.shape[1]) < 2**31
            and can_use_int4_grouped_mm(x.device, (q, scale))):
        if int8_inputs or dual8:
            if dual8:
                from .t8_dual8 import try_project
            else:
                from .t8_w4a8 import try_project
            result = try_project(x,q,scale,groups)
            if result is not None:
                if metrics is not None:
                    metrics[path+"_calls"] += 1
                    metrics[path+"_fallbacks"] -= 1
                    metrics["fused_int4_calls"] += 1
                return result
        try:
            result = _launch(x, q, scale, groups, scale_after_dot, aligned)
            counts = _profile.get()
            if counts is not None:
                counts["fused_int4_calls"] += 1
                counts["aligned_int4_calls"] += int(aligned)
                counts["deferred_scale_calls"] += int(scale_after_dot)
            return result
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 T8 INT4 GEMM unavailable on %s, using unpacked weights. %s",
                        x.device, exc)
    counts = _profile.get()
    if counts is not None:
        counts["fallback_calls"] += 1
    from .weights import unpack
    weights = unpack("convrot_w4a4", (q, scale.reshape(q.shape[:-1])))
    return grouped_mm(x, weights.to(x.dtype), groups, fast=fast)
