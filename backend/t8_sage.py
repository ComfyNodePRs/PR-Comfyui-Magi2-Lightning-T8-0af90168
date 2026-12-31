# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024 by SageAttention team.
# Source: https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py
# T8 modifications: isolate the noncausal Triton path, restore MAGI-2 sink
# probabilities inside Triton, limit scratch space and permit out=Q.
# Local license copy: ../THIRD_PARTY_LICENSES.md#sageattention
"""Optional per-block INT8 QK, FP16 PV SageAttention for one MAGI-2 clip."""
import logging

import torch


_LOG = logging.getLogger(__name__)
_MAX_SCRATCH = 2 * 1024**3


def _fits(n, heads, groups, dim):
    """Bound the full call before any writes. Python products do not overflow."""
    if (n <= 0 or not 0 < groups <= heads <= 65535 or heads % groups
            or dim not in (64, 128) or n * heads * dim >= 2**31):
        return False
    # In-place output. Q8 + K8 + FP16 V + centered K + adjusted sink,
    # block scales and headroom for the mean reduction.
    scratch = n * ((heads + 5*groups)*dim + 8*heads) + 4*groups*dim
    return scratch <= _MAX_SCRATCH


def _compatible(q, k, v, sinks, out, *, windowed=False):
    if (q.ndim != 3 or k.ndim != 3 or q.shape != out.shape or k.shape != v.shape
            or q.dtype not in (torch.float16, torch.bfloat16)
            or any(t.device != q.device or t.dtype != q.dtype or not t.is_contiguous()
                   for t in (q, k, v, out))):
        return False
    n, heads, dim = q.shape
    # Windowed Sage AV bounds scratch and indices separately, before launch.
    if (k.shape[0] != n or k.shape[2] != dim
            or not (windowed or _fits(n, heads, k.shape[1], dim))
            or sinks.shape != (heads,) or sinks.device != q.device
            or sinks.dtype not in (torch.float32, torch.bfloat16, torch.float16)):
        return False
    # Only exact in-place Q or a disjoint destination is allowed.
    dst = out.untyped_storage().data_ptr()
    if dst == q.untyped_storage().data_ptr() and q.data_ptr() != out.data_ptr():
        return False
    return all(dst != t.untyped_storage().data_ptr() for t in (k, v, sinks))


def _gate(q, mean, values, lse2, sinks, out):
    """Undo Smooth-K's logit shift, then include a zero-valued sink per Q head."""
    n, h, d = q.shape
    # Expand just the key means, never the key or value sequences.
    mu = mean.view(-1, d)
    mu = mu.repeat_interleave(h // len(mu), dim=0).unsqueeze(-1)
    # [H, N, D] @ [H, D, 1]. Use FP32 for the normalizer correction.
    if q.is_cuda:
        shift = torch.bmm(q.transpose(0, 1), mu, out_dtype=torch.float32)
    else:
        shift = torch.bmm(q.transpose(0, 1).float(), mu.float())
    mass = shift.view(h, n).mul_(d ** -0.5)
    mass.add_(lse2.view(h, n), alpha=1.0 / 1.44269504)
    mass.sub_(sinks.float().view(h, 1)).sigmoid_()
    # The raw Q is no longer needed, so out may be Q itself.
    torch.mul(values, mass.T.unsqueeze(-1), out=out)


def _run(q, k, v, sinks, out):
    from .t8_sage_quant import per_block_int8
    from .t8_sage_attn import forward

    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        mean = k.mean(0, keepdim=True).unsqueeze(0)
        qi, qs, ki, ks, correction = per_block_int8(q[None], k[None], km=mean,
                                       sm_scale=q.shape[-1] ** -0.5, tensor_layout="NHD",
                                       sinks=sinks.contiguous())
        forward(qi, ki, v[None].half(), qs, ks, tensor_layout="NHD",
                output_dtype=q.dtype, adjusted=correction, out=out[None])


@torch.inference_mode()
def try_sage(q, k, v, sinks, out) -> bool:
    """Try an unpadded [N,H,D] clip. False leaves the input available for fallback."""
    if (not q.is_cuda or torch.version.hip or not _compatible(q, k, v, sinks, out)
            or torch.cuda.get_device_capability(q.device)[0] < 8):
        return False
    try:
        # Never publish partial head groups. The only write to out is in
        # the final launch after all temporary allocations have succeeded.
        _run(q, k, v, sinks, out)
    except torch.OutOfMemoryError:
        return False
    except Exception as exc:
        _LOG.warning("MAGI-2 Triton SageAttention unavailable: %s", exc)
        return False
    return True
