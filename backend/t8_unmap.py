"""Release the layer map before Windows issues non-buffered expert reads.

Retain offsets only for contiguous, uncached, uncompressed ConvRot banks.
The mapped tensor has already been checked against both the layer schema
and the safetensors header. If asynchronous reads fail, read precisely the
requested rows through a fresh buffered handle, with file identity checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import errno
import os

import torch

from .t8_io import _identity, _read_exact, windows_overlapped


def enabled(options, device):
    return (options.prefetch and options.io_profile == "windows_nvme" and
            torch.device(device).type == "cuda" and windows_overlapped(options.io_profile)
            and os.getenv("MAGI2_T8_UNMAP", "1") == "1"
            and options.ram_policy != "compressed" and os.getenv("MAGI2_T8_RAM_CODEC", "0") != "1"
            and not os.getenv("MAGI2_T8_PACK_DIR"))


@dataclass(frozen=True, slots=True)
class FileRows:
    """An explicitly file-backed CPU slice. Never expose a dummy data pointer."""
    path: str
    identity: tuple
    offset: int
    stride: int
    shape: torch.Size
    dtype: torch.dtype
    itemsize: int
    device = torch.device("cpu")

    @classmethod
    def from_part(cls, spec, stat, tensor):
        path, off, stride, shared = spec
        if (shared or tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.ndim < 1
                or off < 0 or stride < 1 or len(tensor)*stride != tensor.nbytes
                or off + tensor.nbytes > stat.st_size):
            raise ValueError("Invalid MAGI-2 file slice")
        return cls(path, _identity(stat), off, stride, tensor.shape, tensor.dtype, tensor.element_size())

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def nbytes(self):
        return self.stride * self.shape[0]

    def element_size(self):
        return self.itemsize

    def is_contiguous(self):
        # There is no host pointer for memcpy. Resolve via the explicit fallback.
        return False

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        if not isinstance(rows, slice) or rows.step not in (1, None):
            raise TypeError("Expected a contiguous range of expert rows")
        start, end, _ = rows.indices(len(self))
        shape = torch.Size((max(0, end-start), *self.shape[1:]))
        return FileRows(self.path, self.identity, self.offset+start*self.stride, self.stride,
                        shape, self.dtype, self.itemsize)

    def load(self, dest=None, *, pin=False):
        if dest is None:
            dest = torch.empty(self.shape, dtype=self.dtype, device="cpu", pin_memory=pin)
        if (dest.device.type != "cpu" or dest.dtype != self.dtype or dest.shape != self.shape
                or not dest.is_contiguous() or dest.nbytes != self.nbytes):
            raise ValueError("Invalid MAGI-2 file read destination")
        if not self.nbytes:
            return dest
        buf = memoryview(dest.view(torch.uint8).reshape(-1).numpy())
        with open(self.path, "rb", buffering=0) as source:
            if _identity(os.fstat(source.fileno())) != self.identity:
                raise OSError(errno.EIO, "MAGI-2 shard changed before buffered fallback")
            _read_exact(source, buf, self.offset)
            if _identity(os.fstat(source.fileno())) != self.identity:
                raise OSError(errno.EIO, "MAGI-2 shard changed during buffered fallback")
        return dest

    def pin_memory(self):
        return self.load(pin=True)

    def to(self, *args, **kwargs):
        return self.load().to(*args, **kwargs)
