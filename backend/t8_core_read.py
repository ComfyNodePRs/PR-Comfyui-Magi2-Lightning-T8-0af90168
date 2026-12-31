"""Two bounded read-ahead windows for uncached projections of the sharded FITQ core.

Only uncached MoE-layer weights are staged. Dense layers and expert shards
keep their existing paths. Transfers from a core window to CUDA are blocking.
No persistent layer may retain window-backed projections.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from . import t8_bulk as bulk
from .t8_win_maps import _Slices
from .weights import _host_headroom

log = logging.getLogger(__name__)
MIB = 1 << 20
SLOT = 410*MIB
CHARGE = 2*SLOT + bulk.PAGE


def routed_limit(options, rows, heads, width, k, free):
    """Bound one expert head's row tile while permitting coalesced I/O.

    For eight routes per token the indices and scores for all heads are
    much smaller than the full sequence activations, which are already
    live when measuring free space. Use the normal path outside this case.
    """
    if (not 32768 <= rows <= 86016 or (heads,width,k)!=(16,512,8)
            or options.ram_policy!="fitq_stream" or options.io_profile!="windows_nvme"
            or options.expert_banks or options.expert_policy!="full" or not options.prefetch
            or not options.fast_grouped_mm or options.experts_per_batch>16
            or options.io_window not in ("wide128","wide256")
            or options.int4_kernel!="auto" or options.projection_policy!="per_clip"):
        return 0
    # Two large FITQ transfers plus allocator slack, transient matmuls, and
    # the outstanding per-head sums, indices and scales. All sizes in bytes.
    if free < 2048*MIB + rows*8192:
        return 0
    return 16384 if free >= 3072*MIB else 8192


def reserve(handle, source, cache):
    """Take both windows out of the user's RAM budget before filling any cache."""
    if (not isinstance(handle, _Slices) or cache is None or cache.device.type != "cuda"
            or not cache.direct_cache or cache.frozen or hasattr(cache, "core_slots")
            or cache.remaining < 4096*MIB or cache.remaining+cache.vram_remaining >= 23*1024*MIB
            or _host_headroom() < CHARGE+128*MIB):
        return
    check(handle, Path(source))
    try:
        owner = torch.empty(CHARGE, dtype=torch.uint8, device="cpu")
    except (RuntimeError, MemoryError) as exc:
        log.warning("MAGI-2 core windows unavailable, using mapped weights. %s", exc)
        return
    cache.core_slots = bulk.aligned(owner, 2*SLOT).split(SLOT)
    cache.core_identity = bulk._identity(os.fstat(handle._file.fileno()))
    cache.remaining -= CHARGE
    cache.ram_used += CHARGE
    cache.core_window_bytes = CHARGE
    cache.core_read_bytes = cache.core_reads = 0


def check(handle, source, identity=None):
    st = source.stat()
    if (Path(handle._file.name) != source or bulk._identity(st) != bulk._identity(os.fstat(handle._file.fileno()))
            or identity is not None and bulk._identity(st) != identity):
        raise OSError("MAGI-2 shared core identity changed")
    return st


def schedule(handle, cache, file_size, maximum=SLOT):
    groups = {}
    for key, (lo, hi) in handle._offsets.items():
        if (key in cache.tensors or not key.endswith(".weight") or hi-lo < MIB
                or not key.startswith("block.layers.")):
            continue
        layer = key.split(".",3)[2]
        if layer.isdecimal() and 2 <= int(layer) <= 37:
            groups.setdefault(int(layer),[]).append(key)
    result = {}
    for i, keys in groups.items():
        job = bulk.layout(handle._offsets,keys,file_size,maximum)
        if job is None:
            continue
        n,spans,windows = job
        meta = bulk.prepare(handle,windows)
        if meta and len(meta)==len(keys):
            result[i] = (n,spans,meta)
    return result


class Window:
    """Never expose an expired layer handle or share mutable views with HostCache."""
    def __init__(self, handle, slab, plan, current):
        self.handle, self.slab, self.plan, self.current = handle, slab, plan, current

    def keys(self):
        return self.handle.keys()

    def get_tensor(self, key):
        if not self.current():
            raise RuntimeError("Expired MAGI-2 core window")
        if key not in self.plan:
            return self.handle.get_tensor(key)
        lo,hi,dtype,shape = self.plan[key]
        if not 0 <= lo < hi <= self.slab.numel():
            raise ValueError("Invalid MAGI-2 core window")
        # Serialized JSON blobs can leave a tensor at an odd byte offset.
        # The same unaligned CPU representation is used by _Slices.
        count = math.prod(shape)
        if count<=0 or count*torch.empty((),device="meta",dtype=dtype).element_size()!=hi-lo:
            raise ValueError("Invalid MAGI-2 core tensor shape")
        return torch.frombuffer(self.slab.numpy(),dtype=dtype,count=count,offset=lo).reshape(shape)


class Reader:
    def __init__(self, handle, source, st, cache, plans, executor):
        self.handle,self.source,self.st = handle,source,st
        self.cache,self.plans,self.executor = cache,plans,executor
        self.pending = None
        self.index = -1
        self.disabled = False

    def load(self, i):
        n,spans,meta = self.plans[i]
        slab = self.cache.core_slots[i%2][:n]
        check(self.handle,self.source,self.cache.core_identity)
        bulk.populate(bulk.WindowsShard(self.source,self.st,"windows_nvme"),slab,spans,self.source,self.st)
        check(self.handle,self.source,self.cache.core_identity)
        return slab,meta,bulk.physical(spans,self.st.st_size)

    def at(self,i):
        if i!=self.index+1:
            raise RuntimeError("Out-of-order MAGI-2 core layer")
        self.index = i
        result = self.handle
        if self.pending is not None:
            idx,future = self.pending
            self.pending = None
            if idx!=i:
                raise RuntimeError("Inconsistent MAGI-2 core slot")
            try:
                data,plan,read = future.result()
            except OSError as exc:
                check(self.handle,self.source,self.cache.core_identity)
                self.disabled = True
                log.warning("MAGI-2 core read failed, using mapped projections. %s", exc)
            else:
                check(self.handle,self.source,self.cache.core_identity)
                self.cache.core_read_bytes += read
                self.cache.core_reads += 1
                result = Window(self.handle,data,plan,lambda:self.index==i)
        if not self.disabled and i+1 in self.plans:
            self.pending = (i+1,self.executor.submit(self.load,i+1))
        return result


@contextmanager
def opened(handle, source, cache):
    if not hasattr(cache,"core_slots") or not isinstance(handle,_Slices):
        yield None
        return
    source = Path(source)
    st = check(handle,source,cache.core_identity)
    plans = schedule(handle,cache,st.st_size)
    if not plans:
        yield None
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-fitq-core") as worker:
        reader = Reader(handle,source,st,cache,plans,worker)
        try:
            yield reader
        finally:
            # Drain the outstanding read before exiting the shared file scope.
            reader.index = -2
            if reader.pending is not None:
                reader.pending[1].cancel()
