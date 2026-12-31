"""Reuse a prepared MoE layer only inside its own sampling invocation.

Whole tensors continue to belong to HostCache. Uncached expert banks must
be file descriptors (FileRows) with checked identities, never file mappings.
Reject layers retaining any uncharged CPU projection, activation or large
additional buffer. The LoRA lookup stays dynamic on each forward.
"""
from __future__ import annotations

from pathlib import Path
from .t8_unmap import FileRows


def identity(path):
    if isinstance(path,tuple):
        # A FITQ MoE layer depends on both shared core and per-layer bank.
        values = tuple(identity(p) for p in path)
        return (tuple(v[0] for v in values),*(v[1:] for v in values))
    path = Path(path)
    st = path.stat()
    return (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def retained_bytes(layer, cache, device, prefix, maximum):
    """Count the additional allocations, rejecting unmapped or unowned banks."""
    total = 0
    for block in layer.modules():
        for bank in getattr(block,"_t8_native_experts",()):
            if not bank.parts or not all(isinstance(p,FileRows) for p in bank.parts):
                return None
        for name in ("matrix", "source_W_gate_up", "source_W_down"):
            m = getattr(block, name, None)
            if m is None:
                continue
            if (m.fmt not in ("convrot_w4a4","bf16","fitq2") or getattr(m,"packed_cpu",None) is not None
                    or len(m.parts) != len(m.names)):
                return None
            if m.fmt == "fitq2":
                # Unregistered signed FWHT tables and core row scales
                # remain live with the prepared layer. Include them too.
                for x in m.auxiliary:
                    if x.device != device:
                        return None
                    total += x.untyped_storage().nbytes()
                    if total > maximum:
                        return None
            for key, part in zip(m.names, m.parts):
                if (not isinstance(part, FileRows)
                        and cache.tensors.get(key) is not part):
                    return None
    for tensors in (layer.named_parameters(),layer.named_buffers()):
        for name, x in tensors:
            if x.device != device:
                return None
            shared = cache.tensors.get(prefix+name)
            if shared is not None and shared.device == device and shared.data_ptr() == x.data_ptr():
                continue
            total += x.untyped_storage().nbytes()
            if total > maximum:
                return None
    return total


class Layers:
    def __init__(self, limit=16*1024**2):
        self.limit = limit
        self.used = self.hits = self.misses = 0
        self.entries = {}

    def find(self, index, path, cache, cfg, device):
        entry = self.entries.get(index)
        if entry is not None:
            source, owner, shape, place, layer = entry
            if source != identity(path) or owner is not cache or shape is not cfg or place != device:
                raise RuntimeError("MAGI-2 layer source changed during sampling")
            self.hits += 1
            return layer
        self.misses += 1
        return None

    def register(self, index, source, cache, cfg, device, layer):
        if identity(source[0]) != source:
            raise RuntimeError("MAGI-2 layer changed while loading")
        if index in self.entries:
            raise RuntimeError("MAGI-2 prepared the same layer twice")
        extra = retained_bytes(layer,cache,device,f"block.layers.{index}.",self.limit-self.used)
        if extra is not None:
            self.entries[index] = (source,cache,cfg,device,layer)
            self.used += extra

    def clear(self):
        self.entries.clear()
        self.used = 0
