# SPDX-License-Identifier: Apache-2.0
# FITQ 2.0 codebook constants, attribution in t8_fitq_codec.py and THIRD_PARTY_LICENSES.md.
"""Compute an expert projection without materializing BF16 weight banks.

Each lane reconstructs one 16-value row of a FITQ tile. A row comes
from two octets (1.35bpw) or four quads (2.25bpw). Only the overlapping
states for this row are loaded. Expansion, FP32 row scaling,
BF16 rounding and the dot product stay local to the same Triton program.
"""
from __future__ import annotations

import logging
import os
import torch
from .grouped import triton, grouped_mm
from . import t8_checked_fusion
from . import t8_fitq_codec as codec


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _coarse(state, A:tl.constexpr, B:tl.constexpr):
        a=(state*A).to(tl.uint32)
        b=(state*B).to(tl.uint32)
        return (a&0x0f0f0f0f)+((a>>4)&0x0f0f0f0f)+(b&0x0f0f0f0f)

    @triton.jit
    def _decode16(X, base, r, STEP:tl.constexpr):
        if STEP == 8:
            p=tl.load(X+base+(r+15)%16).to(tl.uint32)
            q=tl.load(X+base+r).to(tl.uint32)
            s0=(p<<8)|(q>>24)
            s1=(p<<16)|(q>>16)
            s2=(p<<24)|(q>>8)
            s3=q
        else:
            # Block starts occur at bit 2, 10, 18, or 26 of the first word.
            # Wrap only within this 640-bit tile.
            cur=(r*40+618)%640
            idx=cur//32
            shift=cur&31
            a=tl.load(X+base+idx).to(tl.uint32)
            b=tl.load(X+base+(idx+1)%20).to(tl.uint32)
            c=tl.load(X+base+(idx+2)%20).to(tl.uint32)
            s0=(a<<shift)|(b>>(32-shift))
            tail=(b<<shift)|(c>>(32-shift))
            s1=(s0<<10)|(tail>>22)
            s2=(s0<<20)|(tail>>12)
            s3=(s0<<30)|(tail>>2)
        v0=_coarse(s0,0xA4B0A0D3,0xCA260199)
        v1=_coarse(s1,0x56A38BFB,0xE0A3BAE7)
        v2=_coarse(s2,0x67BC822D,0x30541CA5)
        v3=_coarse(s3,0xED744423,0x6764AA37)
        words=tl.interleave(tl.interleave(v0,v2),tl.interleave(v1,v3))
        even=tl.interleave(words&255,(words>>16)&255)
        odd=tl.interleave((words>>8)&255,(words>>24)&255)
        return tl.interleave(even,odd).to(tl.float32)

    @triton.jit
    def _octet(X,base,t,STEP:tl.constexpr,ODD:tl.constexpr):
        # A row contains two 8-value states. Their phases alternate
        # between (0,1) and (2,3), even when the bit range wraps.
        p=((t+1)*STEP+32*STEP-32)%(32*STEP)
        u=tl.load(X+base+p//32).to(tl.uint32)
        v=tl.load(X+base+(p//32+1)%STEP).to(tl.uint32)
        shift=p&31
        s=((u<<shift)|tl.where(shift==0,0,v>>((32-shift)&31))).to(tl.uint32)
        if ODD:
            ca=tl.where((t&2)==0,0x56A38BFB,0xED744423).to(tl.uint32)
            cb=tl.where((t&2)==0,0xE0A3BAE7,0x6764AA37).to(tl.uint32)
        else:
            ca=tl.where((t&2)==0,0xA4B0A0D3,0x67BC822D).to(tl.uint32)
            cb=tl.where((t&2)==0,0xCA260199,0x30541CA5).to(tl.uint32)
        a=(s*ca).to(tl.uint32)
        if STEP==8:
            return a&0x0f0f0f0f,(a>>4)&0x0f0f0f0f
        else:
            b=(s*cb).to(tl.uint32)
            return ((a&0x0f0f0f0f)+((a>>4)&0x0f0f0f0f),
                    (b&0x0f0f0f0f)+((b>>4)&0x0f0f0f0f))

    @triton.jit
    def _decode_octets(X,base,r,STEP:tl.constexpr):
        v0,v1=_octet(X,base,r*2,STEP,False)
        v2,v3=_octet(X,base,r*2+1,STEP,True)
        words=tl.interleave(tl.interleave(v0,v2),tl.interleave(v1,v3))
        even=tl.interleave(words&255,(words>>16)&255)
        odd=tl.interleave((words>>8)&255,(words>>24)&255)
        return tl.interleave(even,odd).to(tl.float32)

    @triton.jit
    def _mm(X,W,Scale,Tiles,Y,UNIT,
            N:tl.constexpr,K:tl.constexpr,STEP:tl.constexpr,
            WORDS:tl.constexpr,CENTER:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
            ALIGN:tl.constexpr):
        pid=tl.program_id(0)
        tile=pid//(N//BN)
        col=pid%(N//BN)*BN+tl.arange(0,BN)
        start=tl.load(Tiles+tile*3)
        end=tl.load(Tiles+tile*3+1)
        expert=tl.load(Tiles+tile*3+2)
        row=start+tl.arange(0,BM)
        scale=tl.load(Scale+expert*N+col)
        outer=(expert*N+col)//16
        inner=col%16
        kk=tl.arange(0,BK)
        tile_k=tl.arange(0,BK//16)
        acc=tl.zeros((BM,BN),tl.float32)
        for t in range(0,K//BK):
            x=tl.load(X+row[:,None]*K+(kk[None,:]+t*BK),
                      mask=row[:,None]<end,other=0.)
            base=(outer[:,None]*(K//16)+(tile_k[None,:]+t*(BK//16)))*WORDS
            if WORDS==STEP:
                v=_decode_octets(W,base,inner[:,None],STEP)
            else:
                v=_decode16(W,base,inner[:,None],STEP)
            w=(((v-CENTER)*UNIT)*scale[:,None]).to(tl.bfloat16)
            if ALIGN:
                w=tl.gather(w,tl.broadcast_to(kk[None,:],BN,BK),axis=1)
            acc=tl.dot(x,tl.trans(w),acc)
        tl.store(Y+row[:,None]*N+col[None,:],acc,mask=row[:,None]<end)


def launch(x,words,scales,groups,code,unit,*,bn=128,bk=64,align=True,warps=4,stages=2):
    """Use the same per-expert row table and BF16 rounding point as grouped_mm."""
    n,k=codec._shape(words,scales,code,unit)
    if (triton is None or code not in codec.BANK_CODES or not x.is_cuda or words.ndim!=3
            or x.ndim!=2 or x.size(1)!=k or x.dtype!=torch.bfloat16 or x.device!=words.device
            or not x.is_contiguous() or x.numel()>=2**31 or len(x)*n>=2**31 or not len(x)
            or bn not in (64,128) or bk not in (32,64) or words.numel()>=2**31
            or n%bn or k%bk or len(groups.counts)!=len(words) or groups.rows!=len(x)):
        raise ValueError("Incompatible FITQ grouped dot inputs")
    with torch.cuda.device(x.device):
        tiles=groups.device_table(x.device)
        out=x.new_empty((len(x),n))
        fmt=codec.CODES[code]
        _mm[(len(tiles)*(n//bn),)](x,words,scales,tiles,out,float(unit),n,k,
             fmt.stride,fmt.words,fmt.center,groups.bm,bn,bk,align,num_warps=warps,num_stages=stages)
    return out


_failed = set()


def choose(device,options,rows,count):
    """Start conservatively. Long groups amortize a single explicit expansion."""
    if (not options.fast_grouped_mm or options.int4_kernel=="unpack" or triton is None
            or device.type!="cuda" or torch.version.hip or device in _failed or rows<=0 or count<=0):
        return 0
    rule=os.getenv("MAGI2_T8_FITQ_GEMM","auto")
    if rule=="0":
        return 0
    if rule in ("64","128"):
        return int(rule)
    if torch.cuda.get_device_capability(device)!=(12,0):
        return 0
    if rows<=256*count:
        return 64
    # The paired gate/up + down benchmark used uneven 32-expert chunks.
    # Keep the original cutoff for all other sizes and CUDA stacks.
    if (count==32 and rows<=384*count and
            t8_checked_fusion.enabled("MAGI2_T8_FITQ_MID",device,triton)):
        return 64
    return 0


def note(key):
    from .t8_int4 import _profile
    profile=_profile.get()
    if profile is not None:
        profile[key]=profile.get(key,0)+1


def project(x,parts,groups,bank,bn):
    """Fallback on compiler/resource incompatibility, never on a CUDA fault."""
    try:
        y=launch(x,parts[0],parts[1],groups,bank.code,bank.unit,bn=bn,align=True)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if not type(exc).__module__.startswith("triton."):
            raise
        _failed.add(x.device)
        logging.getLogger(__name__).warning("Using separate FITQ decode on %s: %s",x.device,exc)
        note("fitq_fallbacks")
        return grouped_mm(x,bank.decode(parts),groups,fast=True)
    note("fitq_fused_calls")
    return y
