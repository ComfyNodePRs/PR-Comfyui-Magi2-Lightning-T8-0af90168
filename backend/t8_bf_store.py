"""Read and validate a limited set of BF16 core matrices into an exact, bounded CPU representation."""
from __future__ import annotations

import logging
from pathlib import Path
import torch

from . import t8_bf_cache as codec
from . import t8_bulk
from .weights import _host_headroom, _cuda_headroom

log=logging.getLogger(__name__)
M=1<<20
TARGET=48*M
G=1024*M
SELECTED={
    'mlp.modality_gate_up_proj.weight':(12288,6144),
    'mlp.modality_down_proj.weight':(18432,2048),
    'attention.linear_proj.weight':(18432,8192),
    'attention.linear_qkv.weight':(30720,6144),
    'mlp.down_proj.weight':(18432,16384),
    'mlp.gate_up_proj.weight':(98304,6144),
}

def match(key,shape):
    fields=key.split('.',3)
    if len(fields)!=4 or fields[:2]!=['block','layers']or not fields[2].isdigit():
        return False
    index=int(fields[2])
    is_moe=fields[3].startswith('mlp.modality_')
    return (0<=index<=39 and is_moe==(2<=index<=37)
            and SELECTED.get(fields[3])==tuple(shape))

def ranges(shape):
    n,k=shape
    if tuple(shape)not in SELECTED.values():
        raise ValueError('Unexpected MAGI-2 BF16 core shape')
    # Keep modality boundaries separate so a projection needs only its own packets.
    grain=TARGET//(2*k)
    for base in range(0,n,n//3):
        stop=base+n//3
        for i in range(base,stop,grain):
            yield i,min(stop,i+grain)

class PacketMatrix:
    fmt='bf16'
    rotated=False
    def __init__(self,key,shape,packets):
        if not match(key,shape):raise ValueError('Unexpected BF16 cache key or shape')
        self.shape=tuple(shape)
        self.names=(key,)
        self.packets=tuple(packets)
        self.nbytes=0
        for (a,b),t in zip(ranges(self.shape),self.packets,strict=True):
            if (t.device.type!='cpu'or t.dtype!=torch.uint8 or not t.is_contiguous()
                    or t.ndim!=1 or t.numel()!=codec.size((b-a)*self.shape[-1])):
                raise ValueError('Invalid BF16 cache storage')
            self.nbytes+=t.nbytes
    @property
    def parts(self):
        # Layer retention checks the cache owner by object identity.
        return (self,)
    def materialize(self,start,end,device):
        n,k=self.shape
        if type(start)is not int or type(end)is not int or not 0<=start<end<=n or torch.device(device).type!='cuda':
            raise ValueError('Unexpected MAGI-2 BF16 cache slice')
        out=torch.empty((end-start,k),device=device,dtype=torch.bfloat16)
        flag=torch.zeros(1,dtype=torch.int32,device=device)
        for (a,b),src in zip(ranges(self.shape),self.packets,strict=True):
            lo=max(a,start)
            hi=min(b,end)
            if lo>=hi:continue
            packed=src.to(device)
            codec.decode(packed,out[lo-start:hi-start],flag,(lo-a)*k)
            del packed
        if flag.item():raise RuntimeError('Damaged in-memory BF16 exponent stream')
        return out

def matches_layer(cache,key,shape):
    value=cache.tensors.get(key)if cache is not None else None
    if not isinstance(value,PacketMatrix):return None
    if value.names!=(key,)or tuple(shape)!=value.shape:
        raise ValueError('BF16 cache does not match this MAGI-2 projection')
    return value

def _check(identity,path,st):
    if identity(path.stat())!=identity(st):
        raise OSError('MAGI-2 core changed during BF16 cache initialization')

def eligible(handle,cache):
    from .t8_win_maps import _Slices
    if (not isinstance(handle,_Slices)or not callable(getattr(torch.cuda,'_compile_kernel',None))
            or cache is None or cache.device.type!='cuda' or cache.frozen or not cache.direct_cache
            or cache.remaining<2*G or torch.version.hip):
        return None
    choices={}
    for key in handle.keys():
        if not key.startswith('block.layers.')or not key.endswith('.weight'):continue
        spec=handle.tensor_spec(key)
        if spec is not None and spec[0]==torch.bfloat16:
            if not match(key,spec[1]):return None
            choices[key]=tuple(spec[1])
    if len(choices)!=88:return None
    # Compile before changing any state. Missing NVRTC leaves regular weights usable.
    try:
        for op in ("bfpack","bfunpack"):
            codec.kernel(op,cache.device)
    except (ImportError,AttributeError,RuntimeError,OSError,TypeError)as exc:
        log.warning("MAGI-2 BF16 cache compiler unavailable. %s",exc)
        return None
    return choices

def order(items,required,choices):
    # Keep the uncompressible weights on device before the compressible ones.
    if choices is None:return sorted(items,key=lambda it:not it[0].endswith(required))
    return sorted(items,key=lambda it:(not it[0].endswith(required),it[0]in choices))

def chunks(choices,offsets,capacity,file_size):
    """Deterministic packet map. A batch may span independent matrices."""
    units={}
    labels={}
    for key,shape in choices.items():
        a,b=offsets[key]
        n,k=shape
        if not match(key,shape)or a<0 or b>file_size or b-a!=2*n*k:
            raise ValueError("Invalid BF16 planning metadata")
        for idx,(first,last)in enumerate(ranges(shape)):
            label=key+"#"+str(idx)
            labels[label]=(key,idx)
            units[label]=(a+2*k*first,a+2*k*last)
    plans=t8_bulk.batches(units,list(units),file_size,capacity)
    ordered=[s for _,_,windows in plans for s in windows]
    if ordered!=sorted(units,key=units.get):
        raise ValueError("Incomplete BF16 read plan")
    return labels,plans

def stream_batches(plans,slots,read,consume):
    """Use two disjoint slices of the existing pinned bulk slab.
    A consumer finishes using a slot before the following read can reuse it.
    """
    from concurrent.futures import ThreadPoolExecutor
    if not plans:return
    if len(slots)!=2:raise ValueError("Expected two independent BF16 staging slots")
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="magi-bf")as workers:
        future=workers.submit(read,slots[0],plans[0])
        for i,plan in enumerate(plans):
            future.result()
            if i+1<len(plans):future=workers.submit(read,slots[(i+1)%2],plans[i+1])
            if consume(slots[i%2],plan)is False:return

def populate(handle,path,cache,interrupt,choices,offsets):
    from .t8_win_maps import _Slices
    if not choices or cache.frozen:return
    if not isinstance(handle,_Slices)or handle._offsets!=offsets:
        raise OSError("Different MAGI-2 core offsets")
    source=Path(path)
    stat=source.stat()
    import os
    _check(t8_bulk._identity,source,os.fstat(handle._file.fileno()))
    remaining=cache.remaining
    selected={}
    for key,shape in sorted(choices.items(),key=lambda item:("modality_" in item[0],item[1][0]*item[1][1])):
        if key in (cache._gpu_keys or ()) or key in cache.tensors:continue
        required=codec.size(shape[0]*shape[1])
        if required>remaining:continue
        selected[key]=shape
        remaining-=required
    if not selected:return
    slab=getattr(cache.bulk,'slab',None)
    page=t8_bulk.PAGE
    if slab is None:
        if _host_headroom()<2*TARGET+8*M:return
        try:
            slab=torch.empty(2*(TARGET+2*page)+page,device='cpu',dtype=torch.uint8)
        except (RuntimeError,MemoryError):
            return
    if slab.dtype!=torch.uint8 or slab.device.type!='cpu'or slab.ndim!=1 or not slab.is_contiguous():
        raise ValueError("Invalid BF16 staging slab")
    capacity=((slab.numel()-page)//(2*page))*page
    if capacity<TARGET+page:return
    slots=t8_bulk.aligned(slab,capacity*2).split(capacity)
    labels,plans=chunks(selected,offsets,capacity,stat.st_size)
    work={}
    skip=set()
    counts={k:len(list(ranges(shape)))for k,shape in selected.items()}
    def read(slot,job):
        size,spans,_=job
        _check(t8_bulk._identity,source,stat)
        t8_bulk.populate(t8_bulk.WindowsShard(source,stat,'windows_nvme'),slot[:size],spans,source,stat)
    def consume(slot,job):
        _,_,windows=job
        for label,(lo,hi)in windows.items():
            interrupt()
            key,j=labels[label]
            if key in skip:continue
            if (_cuda_headroom(cache.device)<4*TARGET+256*M or
                    _host_headroom()<codec.size((hi-lo)//2)+8*M):
                return False
            try:
                # Blocking transfer: even on error no outstanding DMA may outlive the slot.
                data=slot[lo:hi].to(cache.device,copy=True).view(torch.bfloat16)
                p=codec.verified(data)
                del data
            except (torch.cuda.OutOfMemoryError,MemoryError)as exc:
                log.warning("Stopping BF16 cache growth: %s",exc)
                return False
            if p is None:
                skip.add(key)
                work.pop(key,None)
                continue
            chunks_for_key=work.setdefault(key,[])
            if len(chunks_for_key)!=j:raise ValueError("Out-of-order BF16 cache packet")
            chunks_for_key.append(p)
            if len(chunks_for_key)<counts[key]:continue
            value=PacketMatrix(key,selected[key],work.pop(key))
            count=value.shape[0]*value.shape[1]
            if value.nbytes!=codec.size(count)or value.nbytes>cache.remaining:
                raise ValueError("Incorrect BF16 cache accounting")
            _check(t8_bulk._identity,source,stat)
            cache.tensors[key]=value
            cache.remaining-=value.nbytes
            cache.ram_used+=value.nbytes
            cache.direct_cache_bytes+=count*2
            cache.bf_cache_raw=getattr(cache,'bf_cache_raw',0)+count*2
            cache.bf_cache_bytes=getattr(cache,'bf_cache_bytes',0)+value.nbytes
            cache.bf_cache_count=getattr(cache,'bf_cache_count',0)+1
    stream_batches(plans,slots,read,consume)
    _check(t8_bulk._identity,source,stat)
