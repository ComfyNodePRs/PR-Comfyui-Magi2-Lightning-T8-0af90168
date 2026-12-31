"""Optional immutable CUDA residency for a subset of routed weight rows.

Rows are copied only from the first successful, active transfer of that
exact expert. Cache hits patch the outgoing GPU slab on its producer stream.
The host cache, replica, original shard and router retain their own roles.
"""
import os
import torch

GIB=1024**3


def requested(policy):
    """An explicit upper bound, subject to the normal activation/headroom checks."""
    if policy != "rotating_rows":
        return 0.
    try:
        amount=float(os.getenv("MAGI2_T8_DEVICE_ROWS_GIB","0"))
    except ValueError:
        return 0.
    return amount if 0.<amount<=6. else 0.


def reserve_gib(policy, current):
    """Optional smaller CPU reserve for direct, unmapped short-clip reads."""
    if policy!="rotating_rows":
        return current
    try:
        reserve=float(os.getenv("MAGI2_T8_ROW_RESERVE_GIB","15"))
    except ValueError:
        return current
    return min(current,reserve) if 10.5<=reserve<=15. else current


def count(entries, remaining, budget):
    """Spread unused device budget across complete matching gate/down pairs."""
    gate=sum(rank==2 and size==4096*1024**2 and key.endswith(".W_gate_up.weight")
             for rank,key,size in entries)
    down=sum(rank==2 and size==4096*512*1024 and key.endswith(".W_down.weight")
             for rank,key,size in entries)
    if not gate or gate!=down or remaining<=0 or not 0.<budget<=6.:
        return 0
    return min(4096,int(min(remaining,budget*GIB)//(gate*1536*1024)))


class Resident:
    """Fixed row -> slot map, immutable after the first complete copy.

    Each use is queued after the last write event, even across layer reader
    stream changes. Register the allocation with all consuming streams.
    CPU tensors are supported here exclusively for byte-for-byte tests.
    """
    def __init__(self, indices, widths, device):
        if not indices or len(indices)!=len(set(indices)) or any(not 0<=i<4096 for i in indices):
            raise ValueError("Invalid resident row list")
        if len(set(widths))!=2 or min(widths)<=0:
            raise ValueError("Invalid resident row strides")
        self.table={i:j for j,i in enumerate(indices)}
        self.buffers={s:torch.empty(len(indices)*s,dtype=torch.uint8,device=device)for s in widths}
        self.size=sum(t.nbytes for t in self.buffers.values())
        self.saved={s:set() for s in widths}
        self.ready={}
        if self.buffers[widths[0]].is_cuda:
            event=torch.cuda.current_stream(device).record_event()
            self.ready={s:event for s in widths}

    def update(self, storage, stream, first, stride, new, hit):
        """Fill new slots; restore active hits before the consumer's ready event."""
        from .t8_hot_rows import intervals
        if not new and not hit:
            return 0,0
        target=self.buffers[stride]
        if (storage.device!=target.device or storage.dtype!=torch.uint8 or storage.ndim!=1
                or not storage.is_contiguous() or storage.numel()%stride):
            raise ValueError("Invalid MAGI-2 device row transfer")
        if target.is_cuda:
            target.record_stream(stream)
            stream.wait_event(self.ready[stride])
        for src,dst,n in intervals(hit):
            storage[src*stride:(src+n)*stride].copy_(target[dst*stride:(dst+n)*stride],non_blocking=True)
        for src,dst,n in intervals(new):
            target[dst*stride:(dst+n)*stride].copy_(storage[src*stride:(src+n)*stride],non_blocking=True)
        if new:
            if target.is_cuda:
                self.ready[stride]=stream.record_event()
            self.saved[stride].update(first+i for i,_ in new)
        return len(new)*stride,len(hit)*stride


def allocate(owner,indices,widths):
    if not indices:
        return None
    from .weights import _cuda_headroom
    size=sum(widths)*len(indices)
    if (size>owner.vram_remaining or owner.device.type!="cuda"
            or _cuda_headroom(owner.device)<size+3*GIB):
        return None
    try:
        with torch.cuda.device(owner.device):
            rows=Resident(indices,widths,owner.device)
    except (torch.cuda.OutOfMemoryError,MemoryError):
        owner.device_row_limit=0
        return None
    owner.vram_remaining-=rows.size
    owner.vram_used+=rows.size
    return rows
