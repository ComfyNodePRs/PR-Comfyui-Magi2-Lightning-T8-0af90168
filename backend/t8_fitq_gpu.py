# SPDX-License-Identifier: Apache-2.0
# T8 tile decoder using FITQ 2.0 file format constants. See t8_fitq_codec.py
# and THIRD_PARTY_LICENSES.md for upstream attribution and modification notes.
"""Triton decoder for MAGI-2 FITQ 2.0 and orthogonal activation rotation."""
from __future__ import annotations
import torch
from .grouped import triton

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _unpack(X, Scale, W, UNIT, GROUPS, K:tl.constexpr, STEP:tl.constexpr,
                BITS:tl.constexpr, FINE:tl.constexpr, MUL:tl.constexpr,
                DELTA:tl.constexpr, CENTER:tl.constexpr, FOUR:tl.constexpr,
                BLOCK:tl.constexpr, RAW:tl.constexpr=0):
        # Four adjacent values share one 32-bit ring state.
        q=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        valid=q<GROUPS
        tile=q//64
        index=q%64
        origin=tile*(2*STEP+8*FINE)
        cursor=((index+1)*STEP+64*STEP-BITS)%(64*STEP)
        hi=tl.load(X+origin+cursor//32,valid,0).to(tl.uint32)
        lo=tl.load(X+origin+(cursor//32+1)%(2*STEP),valid,0).to(tl.uint32)
        shift=cursor%32
        left=hi<<shift
        right=tl.where(shift!=0,lo>>((32-shift)&31),0).to(tl.uint32)
        state=(left|right)>>(32-BITS)
        phase=index&3
        c0=tl.where(phase<2,tl.where(phase==0,0xA4B0A0D3,0x56A38BFB),
                           tl.where(phase==2,0x67BC822D,0xED744423)).to(tl.uint32)
        c1=tl.where(phase<2,tl.where(phase==0,0xCA260199,0xE0A3BAE7),
                           tl.where(phase==2,0x30541CA5,0x6764AA37)).to(tl.uint32)
        a=(state*c0).to(tl.uint32)
        b=(state*c1).to(tl.uint32)
        coarse=(a&0x0f0f0f0f)+((a>>4)&0x0f0f0f0f)+(b&0x0f0f0f0f)
        if FOUR:
            coarse=coarse+((b>>4)&0x0f0f0f0f)
        detail=origin+2*STEP
        if FINE==4:
            fine=(tl.load(X+detail+index//2,valid,0).to(tl.uint32)>>(4*(index&1)))&0x0f0f0f0f
            raw=(coarse*MUL+fine*DELTA).to(tl.uint32)
        elif FINE==2:
            word=tl.load(X+detail+index//4,valid,0).to(tl.uint32)
            fine=(word>>(2*(index&3)))&0x03030303
            raw=(coarse*MUL+fine*DELTA).to(tl.uint32)
        elif FINE==3:
            lane=index%8
            start=detail+3*(index//8)
            u=tl.load(X+start,valid,0).to(tl.uint32)
            v=tl.load(X+start+1,valid,0).to(tl.uint32)
            w=tl.load(X+start+2,valid,0).to(tl.uint32)
            z=tl.where(lane<2,u,tl.where(lane<4,v,w))
            bottom=(z>>(3*(lane&1)))&0x07070707
            top6=((u>>6)&0x03030303)|((v>>4)&0x04040404)
            top7=((v>>7)&0x01010101)|((w>>5)&0x06060606)
            fine=tl.where(lane<6,bottom,tl.where(lane==6,top6,top7))
            raw=(coarse*MUL+fine*DELTA).to(tl.uint32)
        else:
            raw=coarse
        row=(tile//(K//16))*16+index//4
        col=(tile%(K//16))*16+4*(index%4)
        offs=tl.arange(0,4)
        levels=((raw[:,None]>>(8*offs[None,:]))&255).to(tl.float32)
        if RAW:
            result=(levels-CENTER)*RAW
        else:
            scales=tl.load(Scale+row,valid,0.)
            result=((levels-CENTER)*UNIT)*scales[:,None]
        tl.store(W+(row*K+col)[:,None]+offs[None,:],result,valid[:,None])


    @triton.jit
    def _unpack_octets(X,Scale,W,UNIT,GROUPS,K:tl.constexpr,STEP:tl.constexpr,
                       CENTER:tl.constexpr,BLOCK:tl.constexpr,RAW:tl.constexpr=0):
        # 32 cursors per 16x16 tile. Read only the current expert batch.
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        valid=i<GROUPS
        tile=i//32
        t=i%32
        start=((t+1)*STEP+32*STEP-32)%(32*STEP)
        word=tile*STEP+start//32
        u=tl.load(X+word,valid,0).to(tl.uint32)
        v=tl.load(X+tile*STEP+(start//32+1)%STEP,valid,0).to(tl.uint32)
        shift=start&31
        s=((u<<shift)|tl.where(shift==0,0,v>>((32-shift)&31))).to(tl.uint32)
        phase=t&3
        ca=tl.where(phase<2,tl.where(phase==0,0xA4B0A0D3,0x56A38BFB),
                     tl.where(phase==2,0x67BC822D,0xED744423)).to(tl.uint32)
        a=(s*ca).to(tl.uint32)
        if STEP==8:
            x=a&0x0f0f0f0f
            y=(a>>4)&0x0f0f0f0f
        else:
            cb=tl.where(phase<2,tl.where(phase==0,0xCA260199,0xE0A3BAE7),
                         tl.where(phase==2,0x30541CA5,0x6764AA37)).to(tl.uint32)
            b=(s*cb).to(tl.uint32)
            x=(a&0x0f0f0f0f)+((a>>4)&0x0f0f0f0f)
            y=(b&0x0f0f0f0f)+((b>>4)&0x0f0f0f0f)
        row=tile//(K//16)*16+t//2
        col=tile%(K//16)*16+(t%2)*8
        lane=tl.arange(0,8)
        packed=tl.where(lane[None,:]<4,x[:,None],y[:,None])
        decoded=((packed>>(8*(lane[None,:]&3)))&255).to(tl.float32)
        if RAW:
            z=(decoded-CENTER)*RAW
        else:
            scale=tl.load(Scale+row,valid,0.)
            z=((decoded-CENTER)*UNIT)*scale[:,None]
        tl.store(W+(row*K+col)[:,None]+lane[None,:],z,valid[:,None])


    @triton.jit
    def _rotate(X,S,Y,K:tl.constexpr,R:tl.constexpr,LOG:tl.constexpr):
        # Signs are shared across experts of a head and across tokens.
        pos=tl.program_id(0)*R+tl.arange(0,R)
        col=pos%K
        mask=tl.load(S+col//32).to(tl.uint32)
        neg=(mask>>(col%32))&1
        x=tl.load(X+pos).to(tl.float32)*tl.where(neg==0,1.,-1.)
        for s in tl.static_range(LOG):
            y=tl.reshape(x,(R//(2<<s),2,1<<s))
            a,b=tl.split(tl.permute(y,(0,2,1)))
            x=tl.reshape(tl.permute(tl.join(a+b,a-b),(0,2,1)),(R,))
        tl.store(Y+pos,x*(R**-0.5))


def expand(x,scales,shape,spec,unit,dtype,four,*,raw=0):
    if triton is None:
        raise RuntimeError("FITQ CUDA needs Triton")
    out=torch.empty(shape,device=x.device,dtype=dtype)
    block=256
    groups=out.numel()//spec.values
    grid=(triton.cdiv(groups,block),)
    with torch.cuda.device(x.device):
        if spec.values==8:
            _unpack_octets[grid](x,scales,out,unit,groups,shape[-1],
                    spec.stride,spec.center,block,raw,num_warps=4)
        else:
            _unpack[grid](x,scales,out,unit,groups,shape[-1],
                    spec.stride,spec.state_bits,spec.detail,spec.coarse_scale,
                    spec.detail_scale,spec.center,four,block,raw,num_warps=4)
    return out


def transform(x,sign,block):
    if triton is None:
        raise RuntimeError("FITQ CUDA needs Triton")
    out=torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            _rotate[(x.numel()//block,)](x,sign,out,x.size(-1),block,
                                       block.bit_length()-1,num_warps=1)
    return out
