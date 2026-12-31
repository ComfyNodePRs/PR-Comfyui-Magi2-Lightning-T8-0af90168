"""Optional, losslessly compressed ConvRot expert files. No automatic writes.

Only an explicitly selected, locally generated pack may replace matching
gate/down reads. Adapters, dense projections, scales and routing still come
from the selected safetensors checkpoint.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import t8_entropy
from .t8_io import WindowsShard, sector_window, windows_overlapped

VERSION = "t8-convrot-rans-1"
PLANES = ("W_gate_up", "W_down")
log = logging.getLogger(__name__)


def identity(path):
    path = Path(path)
    st = path.stat()
    return (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def names(root, source):
    base = Path(root) / Path(source).name
    return tuple(Path(str(base) + suffix) for suffix in (".t8pack", ".t8idx", ".t8json"))


def fingerprint(source):
    with Path(source).open("rb") as f:
        raw = f.read(8)
        size = int.from_bytes(raw, "little")
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid MAGI-2 header length")
        return sha256(raw + f.read(size)).hexdigest()


@lru_cache(maxsize=40)
def metadata(original, pack, index, manifest):
    if manifest[3] > 65536:
        raise ValueError("Oversized packed weight descriptor")
    doc = json.loads(Path(manifest[0]).read_text(encoding="utf8"))
    if (doc.get("version") != VERSION or doc.get("block") != t8_entropy.RAW
            or doc.get("source") != list(original) or doc.get("header") != fingerprint(original[0])
            or doc.get("packed") != list(pack) or doc.get("index") != list(index)):
        raise ValueError("Compressed cache belongs to a different model or has changed")
    planes = doc["planes"]
    if (len(planes) != 2 or tuple(x["name"] for x in planes) != PLANES
            or any(x["rows"] != 4096 for x in planes)
            or [x["stride"] for x in planes] != [1048576, 524288]):
        raise ValueError("Unexpected ConvRot cache dimensions")
    counts = [int(x["rows"] * x["stride"] // t8_entropy.RAW + 1) for x in planes]
    if index[3] != sum(counts) * 8:
        raise ValueError("Invalid compressed cache index length")
    raw = Path(index[0]).read_bytes()
    if sha256(raw).hexdigest() != doc["index_sha256"]:
        raise ValueError("Compressed cache index checksum mismatch")
    tables = np.split(np.frombuffer(raw, dtype="<i8"), [counts[0]])
    low = 0
    for table in tables:
        if (int(table[0]) != low or table.min() < 0 or table.max() > pack[3] or (table & 3).any()
                or np.diff(table).min() < 128 or np.diff(table).max() > t8_entropy.RAW):
            raise ValueError("Invalid compressed cache offset")
        low = int(table[-1])
    if pack[3] != (low + 4095) & ~4095:
        raise ValueError("Unexpected compressed cache padding")
    return tables


def windows(tables, strides, first, last, active, limit):
    """Prepare one sorted scatter read and two compact GPU offset tables."""
    rows = last - first
    if not 1 <= rows <= 128 or first < 0:
        raise ValueError("Invalid expert batch")
    spans = active[1] if active and active[0] == rows else ((0, rows),)
    reads, indexes = [], []
    blocks = [s // t8_entropy.RAW for s in strides]
    # At least two blocks per omitted row leave a sentinel between the
    # preceding stop and the following start. MAGI-2 uses 64 and 32.
    if (len(tables) != len(strides) or not blocks or min(blocks) < 2 or
            any(s % t8_entropy.RAW for s in strides)):
        raise ValueError("Invalid packed expert stride")
    cursor = (sum(rows * n + 1 for n in blocks)*4 + 4095) & ~4095
    for n, table in zip(blocks, tables):
        if len(table) <= last*n:
            raise ValueError("Short expert offset table")
        offsets = np.full(rows*n + 1, -1, dtype="<i4")
        prev = -1
        for a, b in spans:
            if not prev < a < b <= rows:
                raise ValueError("Invalid compressed read range")
            prev = b
            values = table[(first+a)*n:(first+b)*n+1]
            pos = int(values[0])
            win = sector_window(cursor, int(values[-1])-pos, pos, limit)
            if win is None:
                raise ValueError("Truncated packed MAGI-2 weights")
            dst, start, off, size = win
            cursor = start + size
            if cursor >= 2**30:
                raise ValueError("Oversized compressed expert batch")
            reads.append((start, size, off))
            offsets[a*n:b*n+1] = values - pos + dst
        indexes.append(offsets)
    return indexes, reads, cursor


def open_for(holder):
    folder = os.getenv("MAGI2_T8_PACK_DIR", "").strip()
    if (not folder or not windows_overlapped(holder._staging.io_profile) or not holder._fds
            or holder.gate.fmt != "convrot_w4a4" or holder.down.fmt != holder.gate.fmt
            or not hasattr(torch.cuda, "_compile_kernel") or torch.version.hip):
        return None
    banks = (holder.gate, holder.down)
    if not all(b._file_parts and b._file_parts[0] and len(b.parts)==2 for b in banks):
        return None
    pairs = [b._file_parts[0] for b in banks]
    path = Path(pairs[0][0])
    strides = [p[2] for p in pairs]
    if (pairs[0][0] != pairs[1][0] or strides != [1048576, 524288]
            or not all(b.shape[0]==4096 and b.parts[0].dtype in (torch.uint8,torch.int8)
                       and b.prefix.endswith(".moe_mlp."+name) for b,name in zip(banks, PLANES))):
        return None
    packed, index, manifest = names(folder, path)
    if not manifest.is_file():
        return None
    try:
        pk = identity(packed)
        tables = metadata(identity(path), pk, identity(index), identity(manifest))
        if identity(packed) != pk:
            raise ValueError("Compressed cache changed during validation")
        t8_entropy.kernel("dec",holder.device)
        return PackedReader(packed, packed.stat(), tables, strides, holder.device)
    except (OSError, ValueError, ImportError, KeyError, RuntimeError, TypeError, AttributeError) as exc:
        log.warning("Using original MAGI-2 weights, packed cache unavailable for %s: %s",path.name,exc)
        return None


class PackedReader:
    """A layer-scoped reader. The producer owns the copies and the error word."""

    def __init__(self, path, stat, tables, strides, device):
        self.reader = WindowsShard(path,stat,"windows_nvme")
        self.tables, self.strides, self.device = tables, strides, device
        self.error = None
        self.failed = False
        self.last = None

    def stage(self, staging, stream, groups, span, active):
        if self.failed or staging._pageable:
            return None
        first, last = span
        try:
            index, reads, size = windows(self.tables,self.strides,first,last,active,self.reader.size)
            slot = staging._next & 1
            if staging._events[slot] is not None:
                staging._events[slot].synchronize()
                staging._events[slot] = None
            slab = staging._slabs[slot]
            if slab is None or slab.numel() < size or slab.data_ptr() & 4095:
                # Reserve a normal complete batch once instead of growing on
                # every increase in compression ratio or occupied row count.
                capacity = max(size, sum(self.strides)*(last-first)+1024**2)
                base = torch.empty(capacity+4095,device="cpu",dtype=torch.uint8,pin_memory=True)
                pad = (-base.data_ptr())&4095
                slab = base[pad:pad+capacity]
                slab.zero_()
                staging._slabs[slot] = slab
            view = slab[:size].numpy()
            both = np.concatenate(index)
            view[:both.nbytes] = both.view(np.uint8)
            t0 = time.perf_counter()
            self.reader.read_many(memoryview(view),reads)
            elapsed = time.perf_counter()-t0
        except (OSError, ValueError, MemoryError, BufferError) as exc:
            log.warning("Compressed read failed. Using original MAGI-2 weights. %s",exc)
            self.failed = True
            return None
        staging._next += 1
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            if self.error is None:
                self.error = torch.zeros(1,device=self.device,dtype=torch.int32)
            packet = slab[:size].to(self.device,non_blocking=True)
            try:
                cursor = 0
                outputs = []
                for (weight, scale), offsets in zip(groups,index):
                    raw = torch.empty_like(weight,device=self.device)
                    ix = packet[cursor:cursor+offsets.nbytes].view(torch.int32)
                    cursor += offsets.nbytes
                    t8_entropy.decode_into(packet,ix,raw,self.error,sparse=active is not None)
                    outputs.append([raw,scale.to(self.device,non_blocking=True)])
            finally:
                ready = stream.record_event()
                staging._events[slot] = self.last = ready
        actual = sum(n for _,n,_ in reads)
        staging.account_read(actual,elapsed)
        staging.packed_bytes += actual
        staging.packed_batches += 1
        staging.packed_raw_bytes += sum(self.strides)*(
            sum(b-a for a,b in active[1]) if active else last-first)
        return tuple(outputs),ready

    def close(self, verify):
        try:
            if self.last is not None:
                self.last.synchronize()
            if verify and self.error is not None and self.error.item():
                raise ValueError("Damaged MAGI-2 compressed weights. Verify or disable MAGI2_T8_PACK_DIR.")
        finally:
            self.reader.close()
