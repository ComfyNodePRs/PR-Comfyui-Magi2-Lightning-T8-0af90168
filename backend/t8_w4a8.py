"""Opt-in signed INT4 x rowwise INT8 for ConvRot routed projections.

Leave model weights, scales, rotation and biases untouched. Even and odd
channels are split once when quantizing activations. This avoids interleaving
each decoded weight tile on every use. Integer products accumulate exactly
for these two K dimensions, then the row scales are applied in float32.
Activation rounding and delayed weight scaling change the floating output.
"""
import logging

import torch

from .grouped import triton

_failed_devices = set()
log = logging.getLogger(__name__)

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _activations(X, A, S, rows, K: tl.constexpr, M: tl.constexpr):
        row = tl.program_id(0)*M + tl.arange(0,M)
        idx = row[:,None]*K + tl.arange(0,K)[None,:]
        x = tl.load(X+idx, row[:,None]<rows, 0.).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x),axis=1)*(1./127.), 1.e-20)
        v = x/scale[:,None]
        q = (v + tl.where(v>=0., .5, -.5)).to(tl.int8)
        even, odd = tl.split(tl.reshape(q,(M,K//2,2)))
        dst = row[:,None]*K + tl.arange(0,K//2)[None,:]
        tl.store(A+dst,even,row[:,None]<rows)
        tl.store(A+dst+K//2,odd,row[:,None]<rows)
        tl.store(S+row,scale,row<rows)

    @triton.jit
    def _w4a8(A, S, W, R, Tiles, Y, total, N: tl.constexpr, K: tl.constexpr,
              M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        band = 4*(N//BN)
        start = pid//band*4
        height = tl.minimum(4,total-start)
        tile = start + (pid%band)%height
        col = (pid%band)//height
        first = tl.load(Tiles+tile*3)
        last = tl.load(Tiles+tile*3+1)
        expert = tl.load(Tiles+tile*3+2)
        row = first + tl.arange(0,M)
        n = col*BN + tl.arange(0,BN)
        weight = expert*N + n
        sa = tl.load(S+row,row<last,0.)
        sb = tl.load(R+weight)
        acc = tl.zeros((M,BN),tl.int32)
        for i in range(K//BK):
            j = i*(BK//2) + tl.arange(0,BK//2)
            packed = tl.load(W+weight[:,None]*(K//2)+j[None,:]).to(tl.int32)
            even = (((packed&15)^8)-8).to(tl.int8)
            odd = (packed>>4).to(tl.int8)
            off = row[:,None]*K+j[None,:]
            x0 = tl.load(A+off,row[:,None]<last,0)
            x1 = tl.load(A+off+K//2,row[:,None]<last,0)
            acc = tl.dot(x0,tl.trans(even),acc,out_dtype=tl.int32)
            acc = tl.dot(x1,tl.trans(odd),acc,out_dtype=tl.int32)
        result = acc.to(tl.float32)*(sa[:,None]*sb[None,:])
        tl.store(Y+row[:,None]*N+n[None,:],result,row[:,None]<last)


def try_project(x,q,scale,groups):
    """Called after the standard W4 shape, type, device and layout checks."""
    m,k = x.shape
    n = q.shape[1]
    if (triton is None or not x.is_cuda or x.device in _failed_devices
            or (n,k) not in ((4096,512),(512,2048)) or groups.bm not in (32,64)
            or groups.rows!=m or not m):
        return None
    try:
        with torch.cuda.device(x.device):
            tiles = groups.device_table(x.device)
            a = torch.empty_like(x,dtype=torch.int8)
            s = x.new_empty((m,),dtype=torch.float32)
            y = x.new_empty((m,n))
            block = 4096//k
            _activations[(triton.cdiv(m,block),)](x,a,s,m,k,block,num_warps=4)
            _w4a8[(len(tiles)*(n//128),)](a,s,q,scale,tiles,y,len(tiles),n,k,groups.bm,128,128,
                                           num_warps=4,num_stages=3)
            return y
    except torch.cuda.OutOfMemoryError:
        return None
    except Exception as exc:
        _failed_devices.add(x.device)
        log.warning("MAGI-2 W4A8 unavailable on %s, using BF16 activations: %s",x.device,exc)
        return None
