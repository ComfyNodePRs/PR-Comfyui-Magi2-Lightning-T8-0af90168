"""Load persistent tensors straight from a Windows shard into their final CPU buffer.

Unlike copying a memory map, these reads do not put a second, file-backed copy
of a multi-GiB expert bank in the process working set during initialization.
"""
from __future__ import annotations

import logging
import os

import torch

from .t8_io import WindowsShard, sector_window, windows_overlapped

log = logging.getLogger(__name__)


def supported(profile):
    return (profile == "windows_nvme" and windows_overlapped(profile)
            and os.getenv("MAGI2_T8_CACHE_DIRECT", "1") != "0")


def load_tensor(source, stat, span, tensor):
    """Return an owned CPU tensor, or None to use the existing mapped path."""
    if (span is None or tensor.device.type != "cpu" or not tensor.is_contiguous()
            or not tensor.nbytes or span[1] - span[0] != tensor.nbytes):
        return None
    window = sector_window(0, tensor.nbytes, span[0], stat.st_size)
    if window is None or span[0] % tensor.element_size():
        return None
    offset, start, file_off, size = window
    # One extra page allows a sector-aligned I/O base even when the tensor
    # allocator returns a 64-byte aligned address.
    owner = torch.empty(size + 4095, device="cpu", dtype=torch.uint8)
    shift = (-owner.data_ptr()) & 4095
    block = owner[shift:shift + size]
    reader = WindowsShard(source, stat, "windows_nvme")
    try:
        reader.read_many(memoryview(block.numpy()), [(start, size, file_off)])
    except (OSError, TypeError, BufferError, ValueError) as exc:
        log.warning("Using mapped MAGI-2 cache after direct read failure in %s: %s", source, exc)
        return None
    finally:
        reader.close()
    return block[offset:offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
