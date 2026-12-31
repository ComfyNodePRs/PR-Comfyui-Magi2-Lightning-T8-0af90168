# SPDX-License-Identifier: Apache-2.0
# Format constants and bit layout per Morrowmake/fitq FORMAT.md
# (Copyright 2026 Morrowmake, CC BY 4.0) and IHaBiS02/ComfyUI-FITQ
# fitq_comfy/spec.py (Copyright 2026 IHaBiS02 / comfyui-fitq contributors,
# Apache-2.0, 361d629e3e83148ea494eec1ae80ab7febfbc4f0).
# T8 implementation: independent vectorized tile reader and Triton backend
# for the ten formats used by the sharded 482B 2.25 and 1.35 bpw releases.
"""Read FITQ 2.0 row-major 16x16 tiles, preserving the signed rotation.

The model uses FP32 per-row scales with scalar units, plus a single input
sign mask per projection (shared across experts of one routing head).
Only the requested rows or experts are decompressed.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

MULT_A=(0xA4B0A0D3,0x56A38BFB,0x67BC822D,0xED744423)
MULT_B=(0xCA260199,0xE0A3BAE7,0x30541CA5,0x6764AA37)


@dataclass(frozen=True)
class Codec:
    stride: int
    state_bits: int
    detail: int
    coarse_scale: int
    detail_scale: int
    center: float
    values: int = 4  # values per ring cursor

    @property
    def words(self):
        return (8//self.values)*self.stride+8*self.detail


BANK_135 = ("fq1","fq1p25","fq1p5")
BANK_225 = ("fq2","fq2p5")
BANK_CODES = BANK_135 + BANK_225
CORE_CODES = ("fq4","fq4p5","fq5","fq5p5","fq6")


CODES={
    "fq1":Codec(8,32,0,1,0,7.5,8),
    "fq1p25":Codec(10,32,0,1,0,15.,8),
    "fq1p5":Codec(12,32,0,1,0,15.,8),
    "fq2":Codec(8,32,0,1,0,22.5),
    "fq2p5":Codec(10,32,0,1,0,22.5),
    "fq4":Codec(8,32,2,1,4,28.5),
    "fq4p5":Codec(10,32,2,1,4,28.5),
    "fq5":Codec(8,32,3,4,7,114.5),
    "fq5p5":Codec(6,24,4,3,4,97.5),
    "fq6":Codec(8,32,4,3,4,120.),
}


def _indices(spec):
    # Each cursor expands to either one or two 4-byte vectors.
    offset=np.arange(1,256//spec.values+1,dtype=np.uint32)*spec.stride
    ring=spec.words-8*spec.detail
    start=(offset+ring*32-spec.state_bits)%(ring*32)
    idx=start//32
    return idx,(idx+1)%ring,start%32


def decode_bytes(packed,code):
    """Reference on CPU. Accept complete tiles only, bounded by the caller."""
    spec=CODES[code]
    x=np.asarray(packed)
    if x.ndim!=2 or x.shape[-1]!=spec.words or x.dtype not in (np.int32,np.uint32):
        raise ValueError("FITQ requires complete uint32 tiles")
    src=x.view(np.uint32)
    i,j,shift=_indices(spec)
    state=((src[:,i]<<shift) | (src[:,j]>>(32-shift)))>>(32-spec.state_bits)
    rounds=64//spec.values
    a=state*np.tile(np.array(MULT_A,dtype=np.uint32),rounds)
    lo=np.uint32(0x0f0f0f0f)
    if spec.values==8:
        # FITQ2-U4 stores both halves of one product. Q2 uses the sum
        # of two nibbles in each byte, once for each multiplier.
        v=np.empty((len(src),64),dtype=np.uint32)
        if code=="fq1":
            v[:,::2]=a&lo
            v[:,1::2]=(a>>4)&lo
        else:
            b=state*np.tile(np.array(MULT_B,dtype=np.uint32),rounds)
            v[:,::2]=(a&lo)+((a>>4)&lo)
            v[:,1::2]=(b&lo)+((b>>4)&lo)
        return v.astype('<u4',copy=False).view('u1').reshape(-1,16,16)
    b=state*np.tile(np.array(MULT_B,dtype=np.uint32),rounds)
    v=(a&lo)+((a>>4)&lo)+(b&lo)
    if code=='fq6':
        v+=(b>>4)&lo
    detail=src[:,spec.stride*2:]
    if spec.detail==2:
        bits=np.empty_like(v)
        for p in range(4):
            bits[:,p::4]=(detail>>(2*p))&0x03030303
    elif spec.detail==4:
        bits=np.empty_like(v)
        bits[:,::2]=detail&lo
        bits[:,1::2]=(detail>>4)&lo
    elif spec.detail==3:
        # Three bytes in parallel carry eight 3-bit refinement indices.
        packed3=detail.reshape(len(x),8,3)
        q,r,s=(packed3[:,:,i] for i in range(3))
        bits=np.empty_like(v)
        for p in range(6):
            bits[:,p::8]=(packed3[:,:,p//2]>>(3*(p%2)))&0x07070707
        bits[:,6::8]=((q>>6)&0x03030303)|((r>>4)&0x04040404)
        bits[:,7::8]=((r>>7)&0x01010101)|((s>>5)&0x06060606)
    if spec.detail:
        v=v*spec.coarse_scale+bits*spec.detail_scale
    return np.ascontiguousarray(v,dtype='<u4').view('u1').reshape(-1,16,16)


def _shape(streams,scales,code,unit):
    spec=CODES.get(code)
    if (spec is None or not math.isfinite(unit) or unit<=0. or streams.ndim not in (2,3)
            or streams.dtype!=torch.int32 or not streams.is_contiguous()
            or scales.dtype!=torch.float32 or scales.device!=streams.device or not scales.is_contiguous()
            or tuple(scales.shape)!=(*streams.shape[:-2],streams.shape[-2]*16)
            or streams.shape[-1]%spec.words or not streams.numel()):
        raise ValueError("Invalid FITQ code, stream shape, scale or unit")
    n,k=streams.shape[-2]*16,streams.shape[-1]//spec.words*16
    if scales.numel()*k>=2**31:
        raise ValueError("FITQ decode window too large")
    return n,k


def unpack(streams,scales,code,unit,*,dtype=torch.bfloat16):
    """Decode rotated weights. Never alter the original scale storage."""
    n,k=_shape(streams,scales,code,unit)
    if dtype not in (torch.bfloat16,torch.float32):
        raise ValueError("FITQ output must be BF16 or FP32")
    spec=CODES[code]
    shape=(*streams.shape[:-2],n,k)
    if streams.is_cuda:
        from .t8_fitq_gpu import expand
        return expand(streams,scales,shape,spec,float(unit),dtype,code=='fq6')
    if streams.device.type!='cpu':
        raise RuntimeError("FITQ requires CUDA with Triton or the CPU reference")
    rows=scales.numel()
    tiles=streams.view(-1,k//16,spec.words).numpy()
    flat=scales.reshape(-1,1)
    target=torch.empty((rows,k),dtype=dtype,device='cpu')
    step=max(1,1024**2//(16*k))
    for i in range(0,len(tiles),step):
        block=tiles[i:i+step]
        words=block.reshape(-1,spec.words)
        decoded=decode_bytes(words,code).reshape(len(block),k//16,16,16)
        matrix=decoded.transpose(0,2,1,3).reshape(-1,k)
        r=slice(i*16,(i+len(block))*16)
        value=torch.from_numpy(matrix).float()
        target[r].copy_(value.sub_(spec.center).mul_(unit).mul_(flat[r]))
    return target.view(shape)


def rotate(x,sign,block):
    """Block-normalized Sylvester transform of an input times its column signs."""
    if (x.ndim<1 or block not in (16,32,64,128,256,512,1024)
            or x.size(-1)%block or sign.dtype!=torch.int32 or not sign.is_contiguous()
            or sign.ndim!=1 or sign.numel()*32!=x.size(-1) or sign.device!=x.device
            or x.dtype not in (torch.bfloat16,torch.float32) or x.numel()>=2**31):
        raise ValueError("Invalid FITQ input or sign layout")
    if x.is_cuda:
        from .t8_fitq_gpu import transform
        return transform(x.contiguous(),sign,block)
    j=torch.arange(32,device=x.device,dtype=torch.int32)
    signs=1-2*((sign[:,None]>>j)&1)
    y=x.float()*signs.flatten().float()
    stage=1
    while stage<block:
        a,b=y.view(-1,2,stage).unbind(1)
        y=torch.stack((a+b,a-b),1)
        stage*=2
    return y.view_as(x).mul_(block**-.5).to(x.dtype)
