"""A fixed signed Hadamard basis for MAGI-2 video-only Q/K residuals.

H H^T = D I. Applying H to both operands in FP32 preserves the logit up
to a common D factor. The fused packer rounds the input to FP16, uses
FP32 dot accumulation and stores the inverse factor in the INT8 scale.
Center correction, context keys, audio/text queries and the sink stay in
the original basis. This optional transformation does not affect weights.
"""
from __future__ import annotations
from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton=None


@lru_cache(maxsize=2)
def _cpu_matrix(d):
    if d not in (64,128):raise ValueError("Expected a MAGI-2 attention head of width 64 or 128")
    # A private generator keeps the user's seed and all global RNGs intact.
    generator=torch.Generator(device="cpu").manual_seed(128)
    a=torch.ones((1,1),device="cpu",dtype=torch.float32)
    while len(a)<d:
        a=torch.cat((torch.cat((a,a),1),torch.cat((a,-a),1)),0)
    signs=torch.randint(0,2,(d,1),device="cpu",generator=generator)*2-1
    return (signs*a).half().contiguous()


@lru_cache(maxsize=8)
def matrix(device,d):
    return _cpu_matrix(d).to(device)


if triton is not None:
    @triton.jit
    def _pack(X,Center,Mean,Rot,Packed,Scales,Initial,length,padded,width,
              H:tl.constexpr,G:tl.constexpr,D:tl.constexpr,M:tl.constexpr,QUERY:tl.constexpr):
        block=tl.program_id(0)
        h=tl.program_id(1)
        rows=block*M+tl.arange(0,M)
        cols=tl.arange(0,D)
        at=(rows*H+h)[:,None]*D+cols[None,:]
        value=tl.load(X+at,rows[:,None]<length,0.).to(tl.float32)
        mean=tl.load(Mean+(h//(H//G))*D+cols).to(tl.float32)
        if QUERY:
            center=tl.load(Center+((block*M//width)*H+h)*D+cols).to(tl.float32)
            value=value-center[None,:]
            factor:tl.constexpr=1.4426950408889634*D**-.5
            shift=tl.sum((value*factor)*mean[None,:],axis=1)
            tl.store(Initial+h*padded+rows,shift)
        else:
            value=value-mean[None,:]
        value=tl.where(rows[:,None]<length,value,0.)
        transform=tl.load(Rot+cols[:,None]*D+cols[None,:])
        # Avoid FP16 overflow on a BF16 outlier without changing the
        # row's dynamic range relative to the other channels.
        divisor=tl.maximum(tl.max(tl.abs(value),axis=1)*(1./32768.),1.)
        rotated=tl.dot((value/divisor[:,None]).to(tl.float16),transform,out_dtype=tl.float32)
        scale=tl.maximum(tl.max(tl.abs(rotated),axis=1)*(1./127.),1.e-30)
        r=rotated/scale[:,None]
        target=(h*padded+rows)[:,None]*D+cols[None,:]
        tl.store(Packed+target,(r+tl.where(r>=0.,.5,-.5)).to(tl.int8))
        # Normalize both operands by sqrt(D), so their individual
        # dequantized values are in an orthonormal basis. Q also carries
        # the usual log2(e)/sqrt(D) attention factor.
        if QUERY:
            scale=scale*(1.4426950408889634/D)
        else:
            scale=scale*(D**-.5)
        tl.store(Scales+h*padded+rows,scale*divisor)


def encode(x,mean,packed,scales,*,center=None,width=0,shift=None):
    n,h,d=x.shape
    p=packed.size(1)
    g=mean.size(0)
    query=center is not None
    if (triton is None or not x.is_cuda or not x.is_contiguous() or not mean.is_contiguous()
            or not 0<g<=h or h%g or d not in (64,128) or n<1 or p%128 or p-n not in range(128)
            or mean.shape!=(g,d) or packed.shape!=(h,p,d) or packed.dtype!=torch.int8
            or scales.shape!=(h,p) or scales.dtype!=torch.float32
            or not packed.is_contiguous() or not scales.is_contiguous()
            or max(h*p*d,n*h*d)>=2**31):
        raise ValueError("Invalid MAGI-2 Hadamard packing layout")
    if query:
        if (width<128 or width%128 or center.shape!=((n+width-1)//width,h,d)
                or not center.is_contiguous() or shift is None or shift.shape!=(h,p)
                or shift.dtype!=torch.float32 or not shift.is_contiguous()):
            raise ValueError("Invalid MAGI-2 query center")
    elif h!=g:
        raise ValueError("Invalid MAGI-2 grouped key dimensions")
    if any(t.device!=x.device for t in (packed,scales,mean,center,shift) if t is not None):
        raise ValueError("MAGI-2 packing inputs must share one device")
    with torch.cuda.device(x.device):
        rot=matrix(x.device,d)
        _pack[(p//64,h)](x,center if query else mean,mean,rot,packed,scales,
                        shift if query else scales,n,p,width if query else 128,
                        h,g,d,64,query,num_warps=4,num_stages=1)
