# SPDX-License-Identifier: Apache-2.0
"""Bound the Windows commit used to open the official FITQ 1.35 and 2.25 bpw cores.

Only the exact header already validated by safetensors and a complete,
known-length file qualify. Other layouts use the normal safetensors path.
Header identity is not an integrity check of the payload. Keep the model
downloader's full-file verification. Nothing is written to the checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import threading

import torch

_SIZE = 25794508885
_HEADER = 169584
_DIGEST = "02160134d58da9eb83d45fcd7051946a085ae325eef5a03df877f8664b12f31c"
_HEADERS = {
    _SIZE: (_HEADER, _DIGEST),
    24776866236: (169656, "6890d3a5d1525b8fb1e0d16a7a14e25cab486d5dcdf0dabdf87f9549d489e18e"),
}
_TYPES = {"BF16": (torch.bfloat16, 2), "I32": (torch.int32, 4),
          "F32": (torch.float32, 4), "U8": (torch.uint8, 1)}


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class _Spec:
    def __init__(self, handle, name):
        self._handle = handle
        self._key = name

    def get_shape(self):
        return list(self._handle._specs[self._key][1])

    def get_dtype(self):
        return self._handle._specs[self._key][0]

    def __getitem__(self, item):
        return self._handle.get_tensor(self._key)[item]


class _Header:
    def __init__(self, fh, raw, size=_SIZE):
        self._fh = fh
        self._lock = threading.Lock()
        source = json.loads(raw[8:])
        self._metadata = source.pop("__metadata__")
        order = sorted(source, key=lambda k: source[k]["data_offsets"])
        specs = {}
        cursor = 0
        for key in order:
            row = source[key]
            dtype, shape = row["dtype"], tuple(row["shape"])
            start, end = row["data_offsets"]
            if (start != cursor or end <= start or end > size - len(raw)
                    or math.prod(shape) * _TYPES[dtype][1] != end - start):
                raise ValueError("Invalid pinned FITQ tensor range")
            specs[key] = dtype, shape, len(raw) + start, len(raw) + end
            cursor = end
        if cursor + len(raw) != size or len(specs) != 1432:
            raise ValueError("Invalid FITQ core length")
        self._specs = specs
        self.offsets = {k: s[2:] for k, s in specs.items()}
        self._keys = sorted(specs)

    def __enter__(self):
        if self._fh.closed:
            raise RuntimeError("FITQ core already closed")
        return self

    def __exit__(self, *_):
        with self._lock:
            self._fh.close()

    def metadata(self):
        return dict(self._metadata)

    def keys(self):
        return self._keys.copy()

    def offset_keys(self):
        return list(self._specs)

    def get_slice(self, key):
        if key not in self._specs:
            raise KeyError(key)
        return _Spec(self, key)

    def get_tensor(self, key):
        dtype, shape, start, end = self._specs[key]
        kind, width = _TYPES[dtype]
        size = end - start
        # Small independent writable buffers avoid using a mapping per scalar.
        # The outer reader already maps large tensors, but header callers can
        # request one directly as well.
        with self._lock:
            if size < 1024**2:
                data = bytearray(size)
                self._fh.seek(start)
                if self._fh.readinto(data) != size:
                    raise OSError("Short FITQ tensor read")
                offset = 0
            else:
                base = start - start % mmap.ALLOCATIONGRANULARITY
                data = mmap.mmap(self._fh.fileno(), end - base, access=mmap.ACCESS_COPY, offset=base)
                offset = start - base
        return torch.frombuffer(data, dtype=kind, count=size // width, offset=offset).view(shape)


def try_open(path):
    if os.getenv("MAGI2_T8_PINNED_CORE", "1") != "1":
        return None
    path = Path(path)
    if path.name != "core.safetensors":
        return None
    size = path.stat().st_size
    if size not in _HEADERS:
        return None
    header, expected = _HEADERS[size]
    fh = path.open("rb", buffering=0)
    try:
        before = _identity(os.fstat(fh.fileno()))
        raw = fh.read(8 + header)
        if (before[2] != size or len(raw) != 8 + header
                or hashlib.sha256(raw).hexdigest() != expected):
            return None
        result = _Header(fh, raw, size)
        if before != _identity(os.fstat(fh.fileno())) or before != _identity(path.stat()):
            raise OSError("FITQ core changed during header inspection")
        fh = None
        return result
    finally:
        if fh is not None:
            fh.close()
