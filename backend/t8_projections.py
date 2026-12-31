"""Keep projection row counts per clip while sharing expert weights.

Changing the leading dimension can change GEMM tiling and rounding. A small
difference before the top-k router can alter later steps. Boundaries follows
the same modality order as a standalone forward. It is attached to just one
ForwardContext, not retained by a weight cache or stored in a module global.
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F


class Boundaries(list):
    """A drop-in modality count list with clip-local subranges."""
    def __init__(self, sizes, counts, device):
        super().__init__(sizes)
        self.counts = tuple(tuple(int(v) for v in row) for row in counts)
        if (not self.counts or any(len(row) != len(sizes) or min(row)<0 or not sum(row)
                                   for row in self.counts)
                or list(map(sum,zip(*self.counts))) != list(sizes)):
            raise ValueError("Invalid MAGI-2 projection boundaries")
        # Inside each modality the sort is stable. Clip j therefore occupies
        # a contiguous slice for each modality, even with unequal references.
        self.parts = tuple(tuple(group) for group in zip(*self.counts))
        position = [0]*len(sizes)
        for i in range(1,len(sizes)):
            position[i] = position[i-1] + sizes[i-1]
        clips = []
        for row in self.counts:
            segments = []
            for kind, length in enumerate(row):
                if length:
                    begin = position[kind]
                    segments.append(torch.arange(begin,begin+length,device=device))
                    position[kind] += length
            clips.append(torch.cat(segments))
        self.clips = tuple(clips)

    @classmethod
    def build(cls, ctx, clips, copies):
        if copies * len(clips) <= 1:
            return ctx.sizes
        if len(clips) == 1:
            rows = [[size//copies for size in ctx.sizes]]
        else:
            rows = torch.stack([torch.bincount(s.modality,minlength=len(ctx.sizes))
                                for s in clips]).tolist()
        return cls(ctx.sizes,rows*copies,ctx.perm.device)


def intervals(sizes, kind, chunk):
    sizes_per_clip = sizes.parts[kind] if isinstance(sizes,Boundaries) else (sizes[kind],)
    start = 0
    for length in sizes_per_clip:
        for i in range(0,length,chunk):
            yield slice(start+i,start+min(i+chunk,length))
        start += length


def blocks(x, out, step, clips=None):
    """Share each materialized matrix across all clips and release scratch promptly."""
    if clips is None:
        for a,b in zip(x.split(step),out.split(step)):
            yield a,b
        return
    for rows in clips:
        for indices in rows.split(step):
            part = out.new_empty(len(indices),out.size(1))
            yield x.index_select(0,indices),part
            out.index_copy_(0,indices,part)


def router(x, weight, clips):
    if clips is None:
        return F.linear(x.float(),weight)
    logits = weight.new_empty(len(x),len(weight))
    for indices in clips:
        y = F.linear(x.index_select(0,indices).float(),weight)
        logits.index_copy_(0,indices,y)
    return logits


# Temporary FP32 contributions for one routing head. Bound the extra memory
# even if the user overrides the normal token limits on long clips.
MAX_TERMS = 192 * 1024**2
MAX_COMPACT = 384 * 1024**2
MAX_WIDE_COMPACT = 576 * 1024**2


def ordered_slots(policy, rows, k, width):
    return (policy=="per_clip" and 1 <= k <= 16 and rows > 0 and width > 0
            and rows*k*width*4 <= MAX_TERMS)


def compact_slots(policy, src, k, width, ram_policy="standard", *, wide=False):
    return (policy == "per_clip" and k == 8 and width == 512 and len(src) > 0
            and src.is_cuda and src.dtype in (torch.bfloat16,torch.float16)
            and len(src)*k*width*2 <= (MAX_WIDE_COMPACT if wide else MAX_COMPACT)
            and os.getenv("MAGI2_T8_COMPACT_SUM","1" if ram_policy=="rotating_rows" else "0") == "1")


class BranchSum:
    """Write once per (token, rank), then reduce slots in a fixed order.

    The route sort is a permutation. Skipped experts are at its end and
    their slots remain zero. No atomic additions to a shared output row.
    """
    def __init__(self, order, rows, width):
        self.rows = rows
        self.width = width
        self.k,rest = divmod(order.numel(),rows)
        if rest or not ordered_slots("per_clip",rows,self.k,width):
            raise ValueError("Invalid expert contribution buffer")
        self.order = order
        self.data = torch.zeros((order.numel(),width),device=order.device,dtype=torch.float32)

    def write(self, offset, value):
        self.data.index_copy_(0,self.order[offset:offset+len(value)],value)

    def finish(self):
        return self.data.view(self.rows,self.k,self.width).sum(1)


class CompactSum:
    """Retain consecutive original terms, postponing the weighting operation."""
    def __init__(self, order, scale, rows, width, *, serial=False, wide=False):
        limit = MAX_WIDE_COMPACT if wide else MAX_COMPACT
        if (rows <= 0 or width != 512 or order.shape != (rows*8,)
                or scale.shape != order.shape or rows*8*width*2 > limit):
            raise ValueError("Invalid compact MAGI-2 branch buffer")
        self.order = order
        self.scale = scale
        self.serial = serial
        self.data = None
        self.valid = 0
        self.width = width

    def write(self, offset, value):
        end = offset + len(value)
        if (self.valid != offset or end > len(self.order) or value.shape != (len(value),self.width)
                or value.dtype not in (torch.bfloat16,torch.float16) or value.device != self.order.device):
            raise ValueError("Non-contiguous or invalid MAGI-2 branches")
        if self.data is None:
            self.data = value.new_empty(len(self.order),self.width)
        if value.dtype != self.data.dtype:
            raise TypeError("Mixed precision within one MAGI-2 routing head")
        self.data[offset:end].copy_(value)
        self.valid = end

    def finish(self):
        if not self.valid:
            return self.scale.new_zeros(len(self.order)//8,self.width)
        from .t8_branch_sum import reduce_sum
        return reduce_sum(self.data,self.scale,self.order,self.valid,serial=self.serial)
