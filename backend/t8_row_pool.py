"""Local RAM row rotation with one reserved layer of spare slots.

Each weight row stays at a fixed address until it has no readers. The CPU
producer registers planned additions before I/O. Retired rows remain
readable for this pass. No tensor is copied between RAM slots, and an
unfilled or failed row remains a miss. Never retain activations or text.
"""
from __future__ import annotations

class Pages:
    """Byte slices into equal-capacity slabs separated by an unused row ID."""
    def __init__(self, capacity, stride):
        self.period = (capacity+1)*stride
        self.buffers = []

    def __getitem__(self, span):
        if not isinstance(span,slice) or span.step is not None or not 0<=span.start<span.stop:
            raise IndexError("Invalid expert row page span")
        i,offset = divmod(span.start,self.period)
        last = offset+span.stop-span.start
        if i>=len(self.buffers) or last>len(self.buffers[i]):
            raise IndexError("Invalid MAGI-2 page bounds")
        return self.buffers[i][offset:last]

    def __setitem__(self, span, value):
        self[span][:] = value


class Pool:
    """Slots shared by layers of one weight cache. The free list has fixed size."""
    def __init__(self, capacity, strides):
        if not 0<capacity<=4096 or len(set(strides))!=len(strides) or min(strides)<=0:
            raise ValueError("Invalid MAGI-2 rotation geometry")
        self.capacity = capacity
        self.pages = {k:Pages(capacity,k) for k in strides}
        self.free = self.grow(capacity)

    @property
    def extra_bytes(self):
        return self.capacity * sum(self.pages)

    def grow(self, count):
        import torch
        if not 0<count<=self.capacity:
            raise ValueError("Invalid MAGI-2 rotation slab")
        buffers = {k:memoryview(torch.empty(count*k,dtype=torch.uint8,device='cpu').numpy())
                   for k in self.pages}
        idx = len(next(iter(self.pages.values())).buffers)
        first = idx*(self.capacity+1)
        slots = list(range(first,first+count))
        for k,bank in self.pages.items():
            bank.buffers.append(buffers[k])
        return slots


class Rotation:
    def __init__(self, pool, rows):
        self.pool = pool
        self.count = len(rows.table)
        slots = pool.grow(self.count)
        rows.table = dict(zip(rows.table,slots))
        self.added = self.evicted = ()

    def begin(self, rows, selected):
        if self.added or self.evicted:
            raise RuntimeError("Previous MAGI-2 cache rotation was not released")
        # A sparsely used layer may request fewer than the available slots.
        # Keep arbitrary previous rows to avoid wasting its assigned capacity.
        selected = list(dict.fromkeys(selected))[:self.count]
        keep = set(selected)
        new = [i for i in selected if i not in rows.table]
        old = [i for i in rows.table if i not in keep][:len(new)]
        if not new:
            return
        if len(old)!=len(new) or len(new)>len(self.pool.free):
            raise RuntimeError("Expert cache slot accounting mismatch")
        self.added,self.evicted = new,old
        slots = self.pool.free[:len(new)]
        del self.pool.free[:len(new)]
        rows.table.update(zip(new,slots))

    def finish(self, rows, *, cancel=False):
        if not self.added:
            return 0
        # A layer may be interrupted or take its file fallback. Return
        # unfilled slots instead of evicting a valid older row in that case.
        count = 0
        spare = []
        for new,old in zip(self.added,self.evicted):
            if not cancel and all(new in saved for saved in rows.saved.values()):
                remove = old
                count += 1
            else:
                remove = new
            spare.append(rows.table.pop(remove))
            for saved in rows.saved.values():
                saved.discard(remove)
        self.pool.free.extend(spare)
        self.pool.free.sort()
        self.added = self.evicted = ()
        return count
