"""Read an optional second-SSD replica of selected ConvRot or FITQ expert rows.

The replica is a byte-for-byte concatenation of aligned extents. Its row
list never participates in routing. On an absent, stale or failed replica
the regular reader still has the complete original shard.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import logging
import os
import re
import struct
import tempfile
from pathlib import Path

from .t8_stripe import Lane, PAGE, WindowsShard, identity

FORMAT = "MAGI2-T8-ROWS-v1"
COUNT = 4096
BANKS = ((".moe_mlp.W_gate_up.weight", 1024**2), (".moe_mlp.W_down.weight", 512*1024))


def paths(folder, source):
    p = Path(folder)/(Path(source).name+".t8rows")
    return p, p.with_suffix(".t8rows.json")


def store_counts(folder, source, counts):
    """Save one fixed-size row histogram, without prompt text or token order."""
    root = Path(folder)/Path(source).name
    root.mkdir(parents=True,exist_ok=True)
    payload = struct.pack("<4096I",*counts)
    with tempfile.NamedTemporaryFile(dir=root,delete=False,suffix=".partial") as f:
        f.write(payload)
    path = Path(f.name)
    os.replace(path,path.with_suffix(".counts"))


def record(folder, source, schedule):
    try:
        counts = [0]*COUNT
        for _, lo, hi, n, _, _ in schedule:
            if not 0 <= lo <= hi <= COUNT or hi-lo != len(n):
                raise ValueError("Invalid MAGI-2 row histogram")
            counts[lo:hi] = n
        store_counts(folder,source,counts)
    except (OSError,ValueError,TypeError,struct.error) as exc:
        logging.getLogger(__name__).warning("Cannot record MAGI-2 replica histogram: %s",exc)


def frequent(folder, source, count, *, block=1):
    """Rank rows by coverage and log-frequency. Weights are used for I/O only."""
    import math
    if not 0 < count <= COUNT:
        raise ValueError("Select between 1 and 4096 rows per layer")
    totals = [0.]*COUNT
    for p in sorted((Path(folder)/Path(source).name).glob("*.counts")):
        if p.stat().st_size != COUNT*4:
            raise ValueError(f"Invalid row histogram in {p}")
        for i,n in enumerate(struct.unpack("<4096I",p.read_bytes())):
            if n:
                totals[i] += 1.+math.log1p(n)
    if max(totals)<=0.:
        raise ValueError(f"No usable MAGI-2 row counts for {Path(source).name}")
    if block!=1:
        from .t8_row_blocks import rank
        return rank({i:n for i,n in enumerate(totals) if n>0},count,block,cap=6.)
    ranked = sorted(range(COUNT),key=totals.__getitem__,reverse=True)
    return sorted(i for i in ranked[:count] if totals[i])


def validate(rows):
    if (not isinstance(rows, (list,tuple)) or not 0 < len(rows) <= COUNT
            or any(type(i) is not int or not 0 <= i < COUNT for i in rows)
            or list(rows) != sorted(set(rows))):
        raise ValueError("Invalid MAGI-2 replica row indices")


def _bounds(offsets, rows, size):
    # A FITQ head is its own tensor, with 256 experts. On disk the heads
    # are interleaved by name (10 before 2). Read the actual tensor offsets.
    if any(k.endswith((".w13.streams",".w2.streams")) for k in offsets):
        banks = {}
        layer = None
        # Bytes per expert in one projection. FITQ 1.35 and 2.25 can
        # each mix projection codes, but never mix the two releases.
        widths = {"w13":(262144,327680,393216,524288,655360),
                  "w2":(131072,163840,196608,262144,327680)}
        family = None
        for key,(a,b) in offsets.items():
            m = re.fullmatch(r"block\.layers\.(\d+)\.mlp\.heads\.(\d+)\.(w13|w2)\.streams",key)
            if not m:
                continue
            index, head, kind = m.groups()
            if layer is None:
                layer = index
            h = int(head)
            width, remainder = divmod(b-a,256)
            if (index != layer or not 0 <= h < 16 or (h,kind) in banks or remainder
                    or not 0 <= a < b <= size or width not in widths[kind]):
                raise ValueError("Unsupported FITQ expert bank")
            small = width in widths[kind][:3]
            if family is not None and family != small:
                raise ValueError("Mixed FITQ expert bank families")
            family = small
            banks[h,kind] = a,width
        if len(banks) != 32:
            raise ValueError("Expected 16 FITQ routing heads with two projections each")
        for i in rows:
            head, expert = divmod(i,256)
            for kind in widths:
                lo, stride = banks[head,kind]
                yield lo + stride*expert, stride
        return
    for suffix, stride in BANKS:
        matches = [v for k,v in offsets.items() if k.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous ConvRot expert bank")
        lo, hi = matches[0]
        if not (0 <= lo < hi <= size and hi-lo == stride*COUNT):
            raise ValueError("Unsupported ConvRot expert dimensions")
        for i in rows:
            yield lo + stride*i, stride


def extents(offsets, rows, size):
    """Round outward into full sectors. Adjacent rows can share an edge page."""
    validate(rows)
    slices = []
    for begin,stride in _bounds(offsets,rows,size):
        last = min((begin+stride+PAGE-1)//PAGE, size//PAGE)*PAGE
        slices.append((begin//PAGE*PAGE,last))
    merged = []
    for a,b in sorted(slices):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a,b))
    return merged


def plan(source, rows, stat):
    from .weights import _tensor_offsets
    offsets = _tensor_offsets(str(source), stat.st_size, stat.st_mtime_ns)
    if not offsets:
        raise ValueError("No safetensors index for MAGI-2 replica")
    return extents(offsets, rows, stat.st_size)


def index_check(data):
    fields = ['version','source','replica','rows','sha256']
    return hashlib.sha256(json.dumps([data[k] for k in fields],separators=(',',':')).encode()).hexdigest()


def descriptor(folder, source):
    side, manifest = paths(folder,source)
    if manifest.stat().st_size > 65536:
        raise ValueError("Oversized replica metadata")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    original = identity(source)
    current = identity(side)
    if (not isinstance(data,dict) or data["version"] != FORMAT
            or data["source"] != list(original) or data["replica"] != list(current)
            or data["index"] != index_check(data)):
        raise ValueError("MAGI-2 row replica or original shard changed")
    spans = plan(source, data["rows"], Path(source).stat())
    stat = side.stat()
    if stat.st_size != sum(b-a for a,b in spans) or current != identity(side) or original != identity(source):
        raise ValueError("Inconsistent MAGI-2 row replica")
    return data, side, stat, spans


def attach(primary, folder):
    if not paths(folder,primary.path)[1].is_file():
        return
    data, side, stat, spans = descriptor(folder,primary.path)
    if tuple(data["source"]) != primary._identity or stat.st_dev == primary._identity[0]:
        raise ValueError("Replica needs a separate SSD and unchanged source weights")
    primary._stripe = Replica(WindowsShard(side, stat, "windows_nvme"), spans, data["rows"])


class Replica(Lane):
    def __init__(self, second, spans, rows):
        super().__init__(second, None, None)
        self.rows = frozenset(rows)
        self.starts, self.ends, self.base = [], [], []
        offset = 0
        for a,b in spans:
            if (a < 0 or a >= b or (a|b)%PAGE or self.ends and a < self.ends[-1]):
                raise ValueError("Unordered MAGI-2 replica ranges")
            self.starts.append(a)
            self.ends.append(b)
            self.base.append(offset-a)
            offset += b-a

    def partition(self, windows):
        main, side = [], []
        high = 0
        for target, count, pos in windows:
            if target < high or count <= 0 or pos < 0 or (target|count|pos)%PAGE:
                raise ValueError("Unaligned or overlapping MAGI-2 replica request")
            high = target+count
            final = pos+count
            i = bisect.bisect_right(self.ends,pos)
            while pos < final:
                if i == len(self.ends) or self.starts[i] >= final:
                    main.append((target,final-pos,pos))
                    break
                if pos < self.starts[i]:
                    amount = self.starts[i]-pos
                    main.append((target,amount,pos))
                    target += amount
                    pos += amount
                amount = min(self.ends[i],final)-pos
                side.append((target,amount,self.base[i]+pos))
                target += amount
                pos += amount
                i += 1
        return main,side
