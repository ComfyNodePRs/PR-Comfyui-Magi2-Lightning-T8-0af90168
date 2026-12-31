"""Windows allows a process to run out of commit even with free physical RAM."""
from __future__ import annotations
import ctypes
import sys
from functools import lru_cache

GIB = 1024**3

class _Status(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]

@lru_cache(maxsize=1)
def _reader():
    query = ctypes.WinDLL("kernel32").GlobalMemoryStatusEx
    query.argtypes = (ctypes.POINTER(_Status),)
    query.restype = ctypes.c_int
    return query

def _status():
    if sys.platform != "win32":
        return None
    try:
        status = _Status()
        status.dwLength = ctypes.sizeof(status)
        if _reader()(ctypes.byref(status)) and 0 < status.ullTotalPageFile:
            return status
    except (AttributeError, OSError):
        pass
    return None

def snapshot():
    """Current process commit limit and bytes still available for commitments."""
    status = _status()
    if status is not None:
        return status.ullTotalPageFile, status.ullAvailPageFile


class SampledMemory:
    """Per invocation, constant storage. Never reset process-wide counters.

    Working set can include shared pages. Private bytes are a commitment,
    not page-file I/O. Lifetime peaks belong to this interval only when a
    new high was observed since entry, including work by other nodes.
    """
    def __init__(self, read):
        self._read = read
        self._first = {}
        self.data = {"samples": 0}
        self.observe()

    def observe(self):
        result = self.data
        try:
            info = self._read()
        except (AttributeError, OSError, RuntimeError):
            return
        status = _status()
        if status is not None:
            for name, size in (("min_available_commit", status.ullAvailPageFile),
                               ("min_available_ram", status.ullAvailPhys)):
                result[name] = min(result.get(name, size), size)
        for name, field, peak in (("private", "private", "peak_pagefile"),
                                  ("working_set", "rss", "peak_wset")):
            size = getattr(info, field, None)
            if size is None:
                continue
            result.setdefault("start_" + name, size)
            result["end_" + name] = size
            key = "max_sampled_" + name
            result[key] = max(result.get(key, 0), size)
            high = getattr(info, peak, None)
            if high is not None and high > self._first.setdefault(name, high):
                result["new_peak_" + name] = high
        result["samples"] += 1

    def finish(self, metrics):
        self.observe()
        if self.data["samples"]:
            metrics["windows_memory_bytes"] = self.data.copy()


def start_report(metrics):
    if metrics is None or sys.platform != "win32":
        return None
    try:
        import psutil
    except ImportError:
        return None
    try:
        process = psutil.Process()
    except (psutil.Error, AttributeError, OSError, RuntimeError):
        return None

    def read():
        try:
            return process.memory_info()
        except psutil.Error as exc:
            raise OSError from exc
    return SampledMemory(read)

def cache_bound(available, commit):
    if commit is None:
        return available
    total, left = commit
    if not 0 <= left <= total or total == 0:
        return available
    # The caller already reserves 8 GiB or more when growing the CPU cache.
    # On a large system-managed page file, try to avoid pushing the total
    # charge through 90% just to keep more optional expert rows resident.
    extra = max(0, min(16 * GIB, total // 10) - 8 * GIB)
    return min(available, max(0, left - extra))
