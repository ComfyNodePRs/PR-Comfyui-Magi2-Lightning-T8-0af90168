"""Sequential GGUF layer prefetch for the MAGI-2 Qwen encoder.

Two pinned CPU buffers and at most one packed layer on the GPU. A model
with nonlocal tensor ordering, low memory, or unsupported storage keeps
the mapped decoder. No user embeddings or model files are persisted.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import logging
import os
import struct
import sys

import torch

from .t8_io import WindowsShard, sector_window, windows_overlapped

_log = logging.getLogger(__name__)
_MIB = 1024**2
_VOCAB_KEYS = frozenset({b"tokenizer.ggml.tokens", b"tokenizer.ggml.merges",
                         b"tokenizer.ggml.token_type", b"tokenizer.ggml.scores"})


def _skip_vocab(data, start, types):
    """Skip only known tokenizer arrays. Qwen uses its external tokenizer."""
    limit = len(data)
    if start < 0 or limit - start < 8:
        raise ValueError("Truncated GGUF metadata key")
    n = struct.unpack_from("<Q", data, start)[0]
    if n > 64 or n + 24 > limit - start:
        return None
    pos = start + 8 + n
    if bytes(data[start + 8:pos]) not in _VOCAB_KEYS:
        return None
    kind, element, count = struct.unpack_from("<IIQ", data, pos)
    if kind != types.ARRAY or count > 2_000_000:
        return None
    pos += 16
    if element == types.STRING:
        read = struct.Struct("<Q").unpack_from
        for _ in range(count):
            if limit - pos < 8:
                raise ValueError("Truncated GGUF vocabulary entry")
            pos += 8 + read(data, pos)[0]
    elif element in (types.INT32, types.UINT32, types.FLOAT32):
        pos += 4 * count
    else:
        return None
    if pos > limit:
        raise ValueError("GGUF vocabulary exceeds the file size")
    return pos


def weights_reader(gguf, path):
    """Keep gguf's tensor validation, alignment and offsets, omitting unused vocabulary objects."""
    base = gguf.GGUFReader
    if (sys.byteorder != "little" or not hasattr(base, "_build_fields")
            or not hasattr(gguf, "GGUFValueType") or os.getenv("MAGI2_T8_GGUF_METADATA", "1") == "0"):
        return base(path, mode="r")

    class WeightReader(base):
        def _build_fields(self, offs, count):
            if getattr(self, "byte_order", "S") == "S":
                return super()._build_fields(offs, count)
            for _ in range(count):
                end = _skip_vocab(self.data, int(offs), gguf.GGUFValueType)
                offs = super()._build_fields(offs, 1) if end is None else end
            return offs

    try:
        return WeightReader(path, mode="r")
    except (AttributeError, TypeError, NotImplementedError):
        # Older or newer GGUFReader internals may not expose this extension point.
        return base(path, mode="r")


def layout(tensors, count, file_size):
    """Use a single window per layer only for tightly grouped GGUFs."""
    plans = []
    blocks = [[] for _ in range(count)]
    for tensor in tensors.values():
        parts = tensor.name.split(".", 2)
        if len(parts) != 3 or parts[0] != "blk" or not parts[1].isdigit():
            continue
        index = int(parts[1])
        if index < count:
            blocks[index].append(tensor)
    for block in blocks:
        if not block:
            return None
        low = min(int(t.data_offset) for t in block)
        high = max(int(t.data_offset) + int(t.n_bytes) for t in block)
        total = sum(int(t.n_bytes) for t in block)
        if (low < 0 or high > file_size or high - low > 384 * _MIB
                or high - low < total or high - low > total + _MIB):
            return None
        window = sector_window(0, high-low, low, file_size)
        if window is None:
            return None
        plans.append(window[2:])
    return plans


class _LayerStream:
    def __init__(self, path, stat, plans, device):
        self.plans = plans
        self.device = device
        self.buffers = []
        self.events = [None, None]
        self.pending = None
        self.index = 0
        size = max(count for _, count in plans)
        for _ in range(2):
            base = torch.empty(size + 4095, device="cpu", dtype=torch.uint8, pin_memory=True)
            lead = (-base.data_ptr()) & 4095
            self.buffers.append(base[lead:lead + size])
        self.reader = WindowsShard(path, stat, "windows_nvme")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-qwen")

    def close(self):
        try:
            self.pool.shutdown(wait=True, cancel_futures=True)
            for event in self.events:
                if event is not None:
                    event.synchronize()
        finally:
            self.reader.close()
            self.buffers.clear()
            self.pending = None

    def _fill(self, index):
        slot = index % 2
        if self.events[slot] is not None:
            self.events[slot].synchronize()
        pos, size = self.plans[index]
        self.reader.read_many(memoryview(self.buffers[slot].numpy()), [(0, size, pos)])
        return size

    def read(self, index):
        if self.pending is None or index != self.index:
            return None
        try:
            size = self.pending.result()
        except (OSError, ValueError, TypeError, BufferError) as exc:
            _log.warning("Using mapped GGUF from layer %d due to a read failure: %s", index, exc)
            self.pending = None
            return None
        slot = index % 2
        packed = self.buffers[slot][:size].to(self.device, non_blocking=True)
        self.events[slot] = torch.cuda.current_stream(self.device).record_event()
        self.index += 1
        self.pending = self.pool.submit(self._fill, self.index) if self.index < len(self.plans) else None
        return self.plans[index][0], packed


def tensor_data(tensor, packet, fast_types):
    """Expose only exact byte ranges with a supported, native encoding."""
    if packet is None:
        return tensor.data
    kind = tensor.tensor_type.name
    if kind not in fast_types and kind not in ("F16", "F32"):
        return tensor.data
    base, packed = packet
    start = int(tensor.data_offset) - base
    nbytes = int(tensor.n_bytes)
    if (start < 0 or start + nbytes > packed.numel() or nbytes != tensor.data.nbytes
            or not tensor.data.dtype.isnative or not tensor.data.flags.c_contiguous):
        return tensor.data
    dtype = {"F16": torch.float16, "F32": torch.float32}.get(kind, torch.uint8)
    if start % dtype.itemsize or dtype.itemsize != tensor.data.itemsize:
        return tensor.data
    return packed[start:start+nbytes].view(dtype).view(tensor.data.shape)


@contextmanager
def layer_prefetch(weights, device, count):
    device = torch.device(device)
    if (device.type != "cuda" or not windows_overlapped("windows_nvme") or not count
            or os.environ.get("MAGI2_T8_QWEN_PREFETCH", "1") == "0"):
        yield
        return
    from .weights import _available_ram, _cuda_headroom
    stream = None
    try:
        if _available_ram() >= 6*1024*_MIB and _cuda_headroom(device) >= 4*1024*_MIB:
            plans = layout(weights.tensors, count, weights.stat.st_size)
            if plans:
                stream = _LayerStream(weights.path, weights.stat, plans, device)
    except (OSError, ValueError, MemoryError, RuntimeError, AttributeError) as exc:
        _log.warning("Using mapped GGUF weights. Unable to prefetch decoder layers: %s", exc)
    if stream is None:
        yield
        return
    try:
        stream.pending = stream.pool.submit(stream._fill, 0)
        weights._prefetch = stream
        _log.info("MAGI-2 Qwen streaming %d GGUF layers with two %.1f MiB buffers", count,
                  stream.buffers[0].numel() / _MIB)
        yield
    finally:
        weights._prefetch = None
        stream.close()
