"""Optional contiguous host-side LoRA staging, scoped to one sample.

The storage is immutable after construction. Torch's pinned allocator owns
the allocation until all outstanding copies finish. Projection order, ranks,
per-modality slicing and the low-rank math are unchanged.
"""
from __future__ import annotations
import os
import torch

_MIB = 1024**2

def capacity():
    try:
        return max(0,min(1024,int(os.getenv('MAGI2_T8_LORA_PIN_MB','0'))))*_MIB
    except ValueError:
        return 0

class Slab:
    __slots__ = ('data','rows')
    def __init__(self,entries,nbytes,pinned=True):
        tmp=entries[0][0]
        self.data=torch.empty(nbytes//tmp.element_size(),dtype=tmp.dtype,device='cpu',pin_memory=pinned)
        self.rows=[]
        pos=0
        def add(x):
            nonlocal pos
            start=pos
            pos+=x.numel()
            self.data[start:pos].copy_(x.reshape(-1))
            return start,pos,x.shape
        for a,b,scale in entries:
            self.rows.append((add(a),add(b),scale))
        assert pos==len(self.data)
    def unpack(self,device):
        flat=self.data.to(device,non_blocking=True)
        def view(info):
            start,end,shape=info
            return flat[start:end].view(shape)
        return tuple((view(a),view(b),scale) for a,b,scale in self.rows)

class Transfer:
    def __init__(self,stats):
        self.remaining=capacity()
        self.stats=stats
        if self.remaining and stats is not None:
            stats.update(lora_pinned_bytes=0,lora_combined_transfers=0,lora_saved_transfers=0)

    def prepare(self,entries,device):
        if not entries or not self.remaining or device.type!='cuda':
            return entries
        nbytes=sum(a.nbytes+b.nbytes for a,b,_ in entries)
        if nbytes>self.remaining or nbytes>64*_MIB:
            return entries
        from .weights import _host_headroom
        if _host_headroom()<nbytes+64*_MIB:
            return entries
        try:
            item=Slab(entries,nbytes)
        except (RuntimeError,MemoryError):
            # No pinned host allocator or a platform-specific pinning cap.
            self.remaining=0
            return entries
        self.remaining-=nbytes
        if self.stats is not None:
            self.stats['lora_pinned_bytes']+=nbytes
        return item

    def fetch(self,item,device):
        if isinstance(item,Slab):
            if self.stats is not None:
                self.stats['lora_combined_transfers']+=1
                self.stats['lora_saved_transfers']+=2*len(item.rows)-1
            return item.unpack(device)
        return tuple((a.to(device),b.to(device),s) for a,b,s in item)
