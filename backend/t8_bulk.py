"""One bounded initialization read for the dense tensors of a ConvRot shard.

Only materialize the same keys the host already assigned to the CUDA cache.
Expert banks are never eligible. Reads are aligned, sorted and coalesced.
The host slab can be reused only after the pending transfers have retired.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

from .t8_io import WindowsShard, sector_window, _identity, _read_exact

log = logging.getLogger(__name__)
PAGE = 4096
MAX_BYTES = 320 * 1024**2


def layout(offsets, selected, file_size, maximum=MAX_BYTES):
    """Return disjoint destination windows and a key-to-slab slice map."""
    items = []
    for key in selected:
        if (key.endswith((".moe_mlp.W_gate_up.weight",".moe_mlp.W_down.weight"))
                or key not in offsets):
            return None
        a,b = offsets[key]
        if not (0 <= a < b <= file_size and b-a <= maximum):
            return None
        win = sector_window(0,b-a,a,file_size)
        if win is not None:
            items.append((a,b,key,win[2],win[2]+win[3]))
    items.sort()
    spans = []
    slices = {}
    before = total = 0
    for a,b,key,start,end in items:
        if a < before:
            return None
        before = b
        if spans and start <= spans[-1][2]+spans[-1][1]:
            dst,amount,pos = spans[-1]
            spans[-1] = (dst,max(amount,end-pos),pos)
        else:
            dst,pos = total,start
            spans.append((dst,end-start,start))
        total = dst+spans[-1][1]
        if total > maximum or len(spans) > 64:
            return None
        slices[key] = (dst+a-pos,dst+b-pos)
    if not spans:
        return None
    return total,spans,slices


def prepare(handle,windows):
    """Read tensor metadata through safetensors before touching any payload."""
    plan = {}
    from .t8_win_maps import _Slices
    for key,(lo,hi) in windows.items():
        if isinstance(handle,_Slices):
            spec=handle.tensor_spec(key)
            if spec is None:
                return None
            dtype,shape,width,count=spec
            if lo<0 or count==0 or hi-lo!=count*width:
                return None
            plan[key]=(lo,hi,dtype,shape)
            continue
        value = handle.get_tensor(key)
        if (value.device.type != 'cpu' or not value.is_contiguous()
                or hi-lo != value.nbytes or lo % value.element_size()):
            return None
        plan[key]=(lo,hi,value.dtype,value.shape)
    return plan


def batches(offsets,selected,file_size,maximum=MAX_BYTES):
    """Split the large first/last dense blocks without ever slicing a tensor."""
    if any(k not in offsets or not 0<=offsets[k][0]<offsets[k][1]<=file_size
           for k in selected):
        return []
    # Use a full destination page for a short last sector. populate() reads
    # only the existing bytes of this sector through a verified plain handle.
    file_size = (file_size+PAGE-1) & -PAGE
    all_at_once = layout(offsets,selected,file_size,maximum)
    if all_at_once is not None:
        return [all_at_once]
    if not selected or any(k not in offsets for k in selected):
        return []
    current,done = [],[]
    previous = -1
    for key in sorted(selected,key=offsets.__getitem__):
        a,z = offsets[key]
        if a<previous or a>=z or z>file_size:
            return []
        previous = z
        if not layout(offsets,[key],file_size,maximum):
            continue
        if current and not layout(offsets,current+[key],file_size,maximum):
            done.append(layout(offsets,current,file_size,maximum))
            current = []
        current.append(key)
    if current:
        done.append(layout(offsets,current,file_size,maximum))
    return done


def view_into(block,spec):
    lo,hi,dtype,shape = spec
    return block[lo:hi].view(dtype).view(shape)


def transfer(block,spec,device):
    if spec is not None:
        lo,hi,dtype,shape = spec
        if lo % dtype.itemsize:
            # Private FITQ headers can put a typed plane at an odd offset.
            # Copy bytes first. The new allocation starts at offset zero.
            aligned = block[lo:hi].to(device,non_blocking=True,copy=True)
            return aligned.view(dtype).view(shape)
    return view_into(block,spec).to(device,non_blocking=True)


def aligned(owner,n):
    offset = (-owner.data_ptr()) & (PAGE-1)
    if offset+n > owner.numel():
        raise ValueError("MAGI-2 bulk staging buffer is too small")
    return owner[offset:offset+n]


def physical(spans,size):
    return sum(min(n,size-off) for _,n,off in spans)


def populate(reader,block,spans,source,stat):
    """A failed window invalidates the transfer. Never publish partial data."""
    try:
        view = memoryview(block.numpy())
        target,start,off = spans[-1]
        if off+start <= stat.st_size:
            reader.read_many(view,spans)
            return
        tail = stat.st_size % PAGE
        if not tail or off+start-PAGE+tail != stat.st_size:
            raise ValueError("Invalid partial MAGI-2 end page")
        full = spans[:-1]
        if start>PAGE:
            full = [*full,(target,start-PAGE,off)]
        if full:
            reader.read_many(view,full)
        pos = target+start-PAGE
        with open(source,'rb',buffering=0) as file:
            if _identity(os.fstat(file.fileno())) != _identity(stat):
                raise OSError("MAGI-2 file changed before reading final page")
            _read_exact(file,view[pos:pos+tail],stat.st_size-tail)
            if _identity(os.fstat(file.fileno())) != _identity(stat):
                raise OSError("MAGI-2 file changed while reading final page")
    finally:
        reader.close()


def upload(block,plan,device):
    stream = torch.cuda.current_stream(device)
    try:
        return {k:transfer(block,spec,device)
                for k,spec in plan.items()}
    finally:
        # The same pinned allocation is used in the next layer. Retire
        # outstanding copies on error as well as on the success path.
        stream.synchronize()


class BulkCache:
    def __init__(self,maximum=MAX_BYTES):
        self.maximum = maximum
        self.slab = None
        self.transferred = self.physical = self.hits = self.spans = 0
        self.disabled = False

    def clear(self):
        self.slab = None

    def fill(self,cache,path,handle):
        from .weights import _tensor_offsets
        if (self.disabled or cache.frozen or not cache.direct_cache or not cache._gpu_keys
                or not cache.vram_remaining or cache.device.type != "cuda"):
            return
        source = Path(path)
        stat = source.stat()
        offsets = _tensor_offsets(str(source),stat.st_size,stat.st_mtime_ns)
        if not offsets:
            return
        selected = {k for k in offsets if k in cache._gpu_keys and k not in cache.tensors
                    and not k.endswith((".moe_mlp.W_gate_up.weight",".moe_mlp.W_down.weight"))}
        if len(selected)<2:
            return
        groups = batches(offsets,selected,stat.st_size,self.maximum)
        if not groups:
            return
        size = sum(b-a for _,_,slices in groups for a,b in slices.values())
        if size > cache.vram_remaining or size < 2*1024**2:
            return
        plans = [prepare(handle,slices) for _,_,slices in groups]
        if any(p is None for p in plans):
            return
        values = {}
        for (n,spans,_),plan in zip(groups,plans):
            result = self._load(source,stat,n,spans,plan,cache.device)
            if result is None:
                return
            values.update(result)
        cache.tensors.update(values)
        cache.vram_remaining -= size
        cache.vram_used += size
        cache.direct_cache_bytes += size
        self.transferred += size
        self.physical += sum(physical(spans,stat.st_size) for _,spans,_ in groups)
        self.spans += sum(len(spans) for _,spans,_ in groups)
        self.hits += 1

    def _load(self,source,stat,n,spans,plan,device):
        from .weights import _host_headroom
        try:
            if self.slab is None:
                if _host_headroom() < self.maximum+PAGE:
                    return
                self.slab = torch.empty(self.maximum+PAGE,device='cpu',dtype=torch.uint8,pin_memory=True)
            block = aligned(self.slab,n)
            populate(WindowsShard(source,stat,'windows_nvme'),block,spans,source,stat)
        except (OSError,TypeError,BufferError,ValueError,MemoryError,RuntimeError) as exc:
            log.warning("Falling back to per-tensor MAGI-2 loading in %s: %s",source,exc)
            self.disabled = True
            self.clear()
            return
        try:
            return upload(block,plan,device)
        except torch.cuda.OutOfMemoryError:
            log.warning("Insufficient VRAM for batched MAGI-2 cache, retrying individual tensors")
            self.disabled = True
            self.clear()
            return
