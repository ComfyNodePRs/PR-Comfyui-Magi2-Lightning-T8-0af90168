"""Per-clip opt-in sparse attention. The regular MAGI-2 sink path is the default."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os

import torch


SOL = {"sol_balanced": 0.0, "sol_fast": 1.0}
LINKED = {"sage_sol": 0.0, "sage_sol_fast": 0.8}
AV_MODES = ("sage_av", "sage_av_hadamard")
MODES = {"dense": 0.0, "qk_int8": 0.0, "sage2": 0.0, "sage_triton": 0.0, "sage_fine": 0.0,
         **dict.fromkeys(AV_MODES, 0.0),
         **dict.fromkeys(SOL, 0.0), **dict.fromkeys(LINKED, 0.0),
         "sparse_50": 0.5, "sparse_80": 0.8, "sparse_95": 0.95,
         "qk_int8_50": 0.5, "qk_int8_80": 0.8, "qk_int8_95": 0.95}
_COUNTERS = ContextVar("t8_attention", default=None)
_STEP = ContextVar("t8_step", default=None)
_PHASE = ContextVar("t8_phase", default=None)
log = logging.getLogger(__name__)


@contextmanager
def profile_attention(metrics, mode):
    counts = dict(attention_requested=mode, sparse_calls=0, dense_calls=0, sparse_fallbacks=0,
                  centroid_calls=0, qk_int8_calls=0, qk_int8_fallbacks=0,
                  sage2_calls=0, sage2_fallbacks=0, sage_triton_calls=0, sage_triton_fallbacks=0,
                  sage_fine_calls=0, sage_fine_fallbacks=0,
                  sage_av_calls=0, sage_av_fallbacks=0, sage_av_protected_calls=0,
                  sage_av_hadamard_calls=0, sage_av_hadamard_fallbacks=0,
                  sage_av_window_calls=0, sage_av_visual_windows=0, sage_av_dense_tail_rows=0,
                  sol_calls=0, sol_fallbacks=0, sol_protected_calls=0,
                  selected_kv_blocks=0, available_kv_blocks=0)
    token = _COUNTERS.set(counts)
    try:
        yield
    finally:
        _COUNTERS.reset(token)
        if metrics is not None:
            metrics.update(counts)


@contextmanager
def diffusion_step(index, total=None, width=1):
    token = _STEP.set(index)
    phase = _PHASE.set((index, total, width))
    try:
        yield
    finally:
        _PHASE.reset(phase)
        _STEP.reset(token)


def staged_attention(mode, valid, video_rows, prefix):
    """Use full-key Sage on both endpoints and whenever SOL cannot protect conditions."""
    if mode not in LINKED:
        return mode
    phase = _PHASE.get()
    if phase is not None:
        index, total, width = phase
        if (total is not None and 0 < index and width >= 1 and index + width < total
                and 0 <= prefix <= video_rows <= valid and video_rows - prefix >= 4096
                and (video_rows - prefix) * 100 > valid * 15):
            return mode
    return "sage_fine"


def _sol_protect(valid, video_rows, prefix):
    step = _STEP.get()
    return ((step is not None and step < 2) or not 0 <= prefix <= video_rows <= valid
            or video_rows - prefix < 4096 or (video_rows - prefix)*100 <= valid*15)


def _attempt(q, k, v, sinks, video_rows, sparsity, protected_prefix=0, quantized=False):
    from .t8_sparse_kernel import try_sparse
    from .t8_sparse_select import centroids, select_blocks
    indices = select_blocks(q, k, video_rows, sparsity, protected_prefix=protected_prefix)
    if indices is None or indices.shape[-1] >= (len(q) + 63) // 64:
        return 0
    correction = None
    if os.getenv("MAGI2_T8_SPARSE_CENTROIDS", "1") != "0":
        correction = centroids(k, v, indices, video_rows)
    kernel = try_sparse
    if quantized:
        from .t8_qk import try_int8
        kernel = try_int8
    if kernel(q, k, v, sinks, indices, q, correction):
        stats = _COUNTERS.get()
        if stats is not None and correction is not None:
            stats["centroid_calls"] += 1
        return indices.shape[-1]
    return 0


def _sage_grouped(q, k, v, sinks, op, max_elements=128*1024**2):
    """Apply external SageAttention2 and restore MAGI's learned sink using natural-log LSE.

    Keep input Q intact until the entire call succeeds. Work within KV groups
    to limit auxiliary memory and 32-bit addressing on long clips.
    """
    n, heads, width = q.shape
    groups = k.shape[1]
    per = heads // groups
    group_chunk = min(groups, max(1, max_elements // (n*width*per)))
    out = torch.empty_like(q)
    for first in range(0, groups, group_chunk):
        size = min(groups-first, group_chunk)
        hs = slice(first*per, (first+size)*per)
        ks = slice(first, first+size)
        queries = q[:, hs].reshape(n,size,per,width).transpose(0,1).contiguous()
        keys = k[:,ks].transpose(0,1).unsqueeze(2).contiguous()
        values = v[:,ks].transpose(0,1).unsqueeze(2).contiguous()
        result, lse = op(queries, keys, values, tensor_layout="NHD", is_causal=False,
                         sm_scale=width**(-0.5), return_lse=True, smooth_k=True)
        if (result.shape != queries.shape or lse.shape != (size,per,n) or lse.dtype != torch.float32
                or result.dtype != q.dtype or result.device != q.device or lse.device != q.device):
            raise ValueError("Unsupported SageAttention2 result or LSE layout")
        # Bound the FP32 gating temporary. Do not assume query-major LSE.
        for row in range(0,n,2048):
            sl = slice(row,row+2048)
            mass = torch.sigmoid(lse[:,:,sl] - sinks[hs].reshape(size,per,1))
            y = result[:,sl].transpose(0,1) * mass.permute(2,0,1).unsqueeze(-1)
            out[sl,hs].copy_(y.flatten(1,2))
        del queries, keys, values, result, lse
    return out


def _sage(q,k,v,sinks):
    import sageattention
    if not hasattr(sageattention, "sageattn_qk_int8_pv_fp8_cuda"):
        raise ImportError("Install a SageAttention 2 build supporting this CUDA device")
    return _sage_grouped(q,k,v,sinks,sageattention.sageattn)


def attend(q, k, v, sinks, valid, video_rows, mode, dense, *, protected_prefix=0, nonvideo_rows=None):
    """Never infer the generated video prefix from the sorted modality sizes.

    QKV rows are in the original sequence order here. The additional reference
    images and video use the VIDEO modality too. Sparse modes must keep
    all reference blocks. sage_av quantizes only visual-to-visual pairs.
    """
    stats = _COUNTERS.get()
    mode = staged_attention(mode, valid, video_rows, protected_prefix)
    sparsity = MODES[mode]
    quantized = mode.startswith("qk_int8")
    if mode in AV_MODES:
        step = _STEP.get()
        if (step is not None and step < 2) or not 0 <= protected_prefix < video_rows <= valid:
            if stats is not None:
                stats["sage_av_protected_calls"] += 1
        else:
            if q.is_cuda and not torch.version.hip and valid == len(q) and q.dtype == torch.bfloat16:
                try:
                    from .t8_sage_av import try_av
                    ok = try_av(q,k,v,sinks,q,video_rows,protected_prefix,nonvideo_rows,stats=stats,
                                rotation=mode == "sage_av_hadamard")
                except (ImportError, AttributeError, OSError) as error:
                    log.warning("MAGI-2 %s unavailable: %s", mode, error)
                    ok = False
                if ok:
                    if stats is not None:
                        stats[mode+"_calls"] += 1
                    return q
            if stats is not None:
                stats[mode+"_fallbacks"] += 1
    if mode in SOL or mode in LINKED or mode in ("sage_triton","sage_fine"):
        kind = "sol" if mode in SOL or mode in LINKED else mode
        protect = mode in SOL and _sol_protect(valid, video_rows, protected_prefix)
        if protect:
            if stats is not None:
                stats["sol_protected_calls"] += 1
        elif (q.is_cuda and not torch.version.hip and valid == len(q) and q.dtype == torch.bfloat16
              and (not stats or not stats[kind+"_fallbacks"])):
            try:
                if kind == "sol":
                    from .t8_sol import try_sol
                    threshold = LINKED[mode] if mode in LINKED else SOL[mode]
                    ok = try_sol(q,k,v,sinks,video_rows,threshold,q,protected_prefix)
                elif kind == "sage_fine":
                    from .t8_sage_rows import try_rows
                    ok = try_rows(q,k,v,sinks,q)
                else:
                    from .t8_sage import try_sage
                    ok = try_sage(q,k,v,sinks,q)
            except torch.OutOfMemoryError:
                raise
            except (ImportError, RuntimeError, ValueError, TypeError, OSError, AttributeError) as error:
                log.warning("MAGI-2 %s unavailable: %s", mode, error)
                ok = False
            if ok:
                if stats is not None:
                    stats[kind+"_calls"] += 1
                return q
            if stats is not None:
                stats[kind+"_fallbacks"] += 1
        if mode in LINKED:
            return attend(q, k, v, sinks, valid, video_rows, "sage_fine", dense,
                          protected_prefix=protected_prefix, nonvideo_rows=nonvideo_rows)
        if kind in ("sage_triton","sage_fine"):
            # When the FP16 path is unavailable try the lower-scratch
            # BF16 implementation, then use regular full attention.
            quantized = True
    if (mode == "sage2" and q.is_cuda and not torch.version.hip and valid == len(q)
            and q.dtype == torch.bfloat16 and (not stats or not stats["sage2_fallbacks"])):
        try:
            result = _sage(q,k,v,sinks)
        except torch.OutOfMemoryError:
            raise
        except (ImportError, RuntimeError, ValueError, TypeError, OSError, AttributeError, AssertionError) as exc:
            if stats is not None:
                stats["sage2_fallbacks"] += 1
            log.warning("MAGI-2 external SageAttention 2 unavailable, using dense attention: %s", exc)
        else:
            if stats is not None:
                stats["sage2_calls"] += 1
            return result
    eligible = ((quantized or sparsity) and q.is_cuda and not torch.version.hip and q.dtype == torch.bfloat16
                and valid == len(q) and (not sparsity or 4096 <= video_rows <= valid)
                and q.shape[-1] == 128 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
                and (not stats or not (stats["sparse_fallbacks"] or stats["qk_int8_fallbacks"])))
    if eligible:
        try:
            if sparsity:
                selected = _attempt(q, k, v, sinks, video_rows, sparsity, protected_prefix, quantized)
            else:
                from .t8_qk import try_int8
                selected = try_int8(q, k, v, sinks, None, q)
        except torch.OutOfMemoryError:
            raise
        except (ImportError, RuntimeError, ValueError, TypeError, OSError) as error:
            log.warning("MAGI-2 %s unavailable, using dense attention: %s", mode, error)
            selected = 0
        if selected:
            if stats is not None and quantized:
                stats["qk_int8_calls"] += 1
            if stats is not None and sparsity:
                stats["sparse_calls"] += 1
                stats["selected_kv_blocks"] += selected
                stats["available_kv_blocks"] += (valid + 63) // 64
            return q
        if stats is not None:
            stats["sparse_fallbacks"] += int(bool(sparsity))
            stats["qk_int8_fallbacks"] += int(quantized)
    if stats is not None:
        stats["dense_calls"] += 1
    return dense(q, k, v, sinks, valid, reuse_query=True)
