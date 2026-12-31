"""Optional parallel reads from a partial local replica on a second SSD.

A stripe contains the first 'width' bytes of every 'period' bytes of a
read-only checkpoint. The original checkpoint always remains sufficient.
The installer and runtime never rewrite, truncate or rename the model.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from .t8_io import WindowsShard

PAGE = 4096
FORMAT = "MAGI2-T8-STRIPES-v1"
log = logging.getLogger(__name__)


def paths(root, model):
    name = Path(model).name
    return Path(root)/(name+".t8lane"), Path(root)/(name+".t8lane.json")


def identity(path):
    st = Path(path).stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def capacity(size, period, width):
    if (not all(type(n) is int for n in (size, period, width)) or size < 0
            or period % PAGE or width % PAGE or not PAGE <= width < period <= 128*1024**2):
        raise ValueError("Invalid MAGI-2 stripe dimensions")
    # End-of-file fragmentation smaller than an aligned read stays on disk 1.
    groups, rem = divmod(size // PAGE * PAGE, period)
    return groups*width + min(rem, width)


def partition(spans, period, width):
    """Map ordered non-overlapping page windows to two independent devices."""
    capacity(0, period, width)
    main, side = [], []
    high = 0
    for dest, count, pos in spans:
        if dest < high or count <= 0 or pos < 0 or (dest | count | pos) % PAGE:
            raise ValueError("Unaligned or overlapping MAGI-2 stripe window")
        high = dest+count
        while count:
            group, offset = divmod(pos, period)
            if offset < width:
                nb = min(count, width-offset)
                side.append((dest, nb, group*width+offset))
            else:
                nb = min(count, period-offset)
                main.append((dest, nb, pos))
            pos += nb
            dest += nb
            count -= nb
    return main, side


def descriptor(folder, source):
    side, manifest = paths(folder, source)
    if manifest.stat().st_size > 8192:
        raise ValueError("Oversized stripe metadata")
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    origin = identity(source)
    here = side.stat()
    if (doc["version"] != FORMAT or doc["source"] != list(origin)
            or doc["replica"] != list(identity(side))
            or here.st_size != capacity(origin[2], doc["period"], doc["width"])):
        raise ValueError("The stripe, its index, or its original file changed")
    return doc, side, here


def attach(primary, root):
    if not primary.overlapped:
        return
    try:
        _, manifest = paths(root, primary.path)
        if not manifest.is_file():
            from .t8_row_lane import attach as attach_rows
            attach_rows(primary, root)
            return
        doc, target, stat = descriptor(root, primary.path)
        if tuple(doc["source"]) != primary._identity or stat.st_dev == primary._identity[0]:
            raise ValueError("Select a separate storage device for the replica")
        primary._stripe = Lane(WindowsShard(target, stat, "windows_nvme"), doc["period"], doc["width"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        log.warning("Using only original MAGI-2 weights for %s: %s", primary.path, exc)


class Lane:
    def __init__(self, second, period, width):
        self.second = second
        self.period = period
        self.width = width
        self.failed = False
        self.service_times = (0., 0.)

    @staticmethod
    def _timed(reader, view, windows):
        started = time.perf_counter()
        reader.read_many(view, windows)
        return time.perf_counter() - started

    def close(self):
        self.second.close()

    def partition(self, windows):
        return partition(windows, self.period, self.width)

    def read(self, primary, view, windows, pool):
        # Only the staging worker calls read(). Publish times of successful
        # concurrent reads after both have retired. Use the whole-batch wall
        # time for primary-only requests and for failures followed by retry.
        self.service_times = (0., 0.)
        if self.failed:
            primary.read_many(view, windows)
            return 0
        main, side = self.partition(windows)
        if not side:
            primary.read_many(view, main)
            return 0
        # The pinned allocation is shared. Retire *both* reads even after
        # an exception, before the caller can retry or reuse either slab.
        if main:
            job = pool.submit(self._timed, self.second, view, side)
            try:
                primary_time = self._timed(primary, view, main)
            except BaseException:
                if not job.cancel():
                    job.exception()
                raise
        else:
            if identity(primary.path) != primary._identity:
                raise OSError("The MAGI-2 source changed during a stripe read")
            job = None
            primary_time = 0.
        try:
            if job is None:
                second_time = self._timed(self.second, view, side)
            else:
                second_time = job.result()
        except (OSError, RuntimeError, BufferError, ValueError, TypeError) as exc:
            self.failed = True
            log.warning("Disabling secondary MAGI-2 stripe, restoring the original batch: %s", exc)
            primary.read_many(view, windows)
            return 0
        self.service_times = (primary_time, second_time)
        return sum(count for _, count, _ in side)
