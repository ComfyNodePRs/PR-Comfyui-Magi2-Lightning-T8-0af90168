"""Compact accumulation of MAGI-2's eight ordered expert projections.

The producer emits a contiguous prefix of a sorted routing permutation.
Omitted ranks occupy its tail. No branch values are quantized here. Keep
the original projection precision and defer FP32 weighting to the final sum.
"""
from __future__ import annotations

import logging
import torch

from .grouped import triton

log = logging.getLogger(__name__)
_failed = set()
_round = None

if triton is not None:
    import triton.language as tl
    try:
        from triton.language.extra.cuda import libdevice as _round
    except ImportError:
        pass

    @triton.jit
    def _weighted_sum(Y, Scale, Inverse, Out, N, Valid,
                      D:tl.constexpr, C:tl.constexpr, T:tl.constexpr, SERIAL:tl.constexpr=False):
        pid = tl.program_id(0)
        row = (pid//(D//C))*T + tl.arange(0,T)
        col = (pid%(D//C))*C + tl.arange(0,C)
        r = row < N
        a = tl.full((T,C),0.,tl.float32)
        b = tl.full((T,C),0.,tl.float32)
        c = tl.full((T,C),0.,tl.float32)
        d = tl.full((T,C),0.,tl.float32)
        # Unroll four lanes in the same order as ATen's strided FP32 sum.
        # Fusion is disabled at launch so rounding occurs after the product.
        for i in tl.static_range(8):
            pos = tl.load(Inverse+row*8+i,mask=r,other=0)
            valid = (pos<Valid)&r
            s = tl.load(Scale+pos,mask=valid,other=0.).to(tl.float32)
            z = tl.load(Y+pos[:,None]*D+col[None,:],mask=valid[:,None],other=0.).to(tl.float32)
            if SERIAL or i%4 == 0:
                a = a + z*s[:,None]
            elif i%4 == 1:
                b = b + z*s[:,None]
            elif i%4 == 2:
                c = c + z*s[:,None]
            else:
                d = d + z*s[:,None]
        if SERIAL:
            summed = a
        else:
            summed = ((a+b)+c)+d
        tl.store(Out+row[:,None]*D+col[None,:],summed,mask=r[:,None])

    @triton.jit
    def _step(Y, Scale, Order, Inverse, Out, Begin, End, D:tl.constexpr):
        i = tl.program_id(0) + Begin
        row = (tl.load(Order+i)//8).to(tl.int32)
        # Only the earliest occurrence of this token *in this chunk*
        # modifies its output. No two programs write the same row.
        pos = tl.load(Inverse+row*8+tl.arange(0,8))
        first = tl.min(tl.where(pos >= Begin, pos, 2147483647),0)
        if i == first:
            d = tl.arange(0,D)
            total = tl.load(Out+row*D+d)
            for j in tl.static_range(8):
                p = tl.load(Inverse+row*8+j)
                if (p >= Begin) & (p < End):
                    y = tl.load(Y+(p-Begin)*D+d).to(tl.float32)
                    w = tl.load(Scale+p)
                    # The scalar scale can lead ptxas to contract a product
                    # with the running sum even with enable_fp_fusion=False.
                    # Match the separate FP32 mul_ before upstream index_add_.
                    total = total + _round.mul_rn(y,w)
            tl.store(Out+row*D+d,total)


def _torch_sum(values, weights, inverse, valid, result, serial=False):
    # Limit temporary FP32 workspace on machines without Triton.
    if not valid:
        return result.zero_()
    for a in range(0,len(result),512):
        rows = inverse[a*8:(a+512)*8]
        positions = rows.clamp_max(valid-1)
        terms = values.index_select(0,positions).float()
        terms.mul_(weights.index_select(0,positions)[:,None])
        terms.masked_fill_((rows>=valid)[:,None],0.)
        x = terms.view(-1,8,result.size(1))
        if serial:
            dst = result[a:a+512].zero_()
            for term in x.unbind(1):
                dst.add_(term)
        else:
            result[a:a+512].copy_(((x[:,0]+x[:,4])+(x[:,1]+x[:,5]))+(x[:,2]+x[:,6])+(x[:,3]+x[:,7]))
    return result


def positions(order, serial=False):
    n = order.numel()
    inverse = torch.empty(n,device=order.device,dtype=torch.int32)
    inverse.scatter_(0,order,torch.arange(n,dtype=torch.int32,device=order.device))
    # The stable argsort of selected experts visits banks in ascending
    # expert id. The source's deterministic index_add_ uses this order.
    if serial:
        inverse = inverse.view(-1,8).sort(dim=1).values.flatten()
    return inverse


def reduce_sum(values, weights, order, valid, *, serial=False):
    n, d = values.shape
    if (not 0 <= valid <= n or n % 8 or order.shape != (n,) or weights.shape != (n,)
            or weights.device != values.device or order.device != values.device
            or not values.is_contiguous() or not weights.is_contiguous()
            or weights.dtype != torch.float32 or order.dtype != torch.int64):
        raise ValueError("Invalid MAGI-2 sorted projections")
    inverse = positions(order,serial)
    result = values.new_empty(n//8,d,dtype=torch.float32)
    device = values.device
    if triton is not None and device.type == 'cuda' and d == 512 and device not in _failed:
        try:
            with torch.cuda.device(device):
                _weighted_sum[(n//8,)](values,weights,inverse,result,n//8,valid,d,512,1,serial,
                                        num_warps=4,num_stages=2,enable_fp_fusion=False)
            return result
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed.add(device)
            log.warning("MAGI-2 ordered sum falling back to torch on %s: %s",device,exc)
    return _torch_sum(values,weights,inverse,valid,result,serial)


_failed_step = set()


class StreamingSum:
    """Preserve the sorted FP32 sum with only one output buffer per head.

    The compact implementation is normally faster. This version is used
    for large sequences or devices that have little scratch space left.
    """
    def __init__(self, order, scale, rows, width):
        if (rows < 1 or order.shape != (rows*8,) or scale.shape != order.shape
                or order.dtype != torch.int64 or scale.dtype != torch.float32
                or order.device != scale.device or width != 512
                or not scale.is_contiguous() or not order.is_contiguous()
                or rows*width >= 2**31):
            raise ValueError("Invalid MAGI-2 streaming sum")
        self.order = order
        self.scale = scale
        self.inverse = positions(order,True)
        self.result = scale.new_zeros((rows,width))
        self.valid = 0

    def _torch(self, start, end, data):
        # At each rank all destination rows are distinct by construction.
        inv = self.inverse.view(-1,8)
        for p in inv.unbind(1):
            ids = ((p>=start)&(p<end)).nonzero().flatten()
            if not len(ids):
                continue
            take = p.index_select(0,ids)
            v = data.index_select(0,take-start).float()
            v.mul_(self.scale.index_select(0,take)[:,None])
            self.result.index_copy_(0,ids,self.result.index_select(0,ids).add_(v))

    def write(self, offset, value):
        end = offset+len(value)
        if (not len(value) or offset != self.valid or end > len(self.order)
                or value.device != self.scale.device or value.shape != (len(value),512)
                or value.dtype not in (torch.float16,torch.bfloat16)):
            raise ValueError("Invalid streamed expert segment")
        device = value.device
        if (value.is_cuda and triton is not None and _round is not None and not torch.version.hip
                and value.is_contiguous()
                and device not in _failed_step and value.numel()<2**31):
            try:
                with torch.cuda.device(device):
                    _step[(len(value),)](value,self.scale,self.order,self.inverse,self.result,offset,end,512,
                                        num_warps=4,num_stages=1,enable_fp_fusion=False)
                self.valid = end
                return
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                _failed_step.add(device)
                log.warning("MAGI-2 streaming sum fallback on %s: %s",device,exc)
        self._torch(offset,end,value)
        self.valid = end

    def finish(self):
        return self.result
