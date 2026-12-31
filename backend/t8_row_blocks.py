"""Optional fixed-width placement for contiguous expert row caches.

All ranking is local to one layer and only affects byte placement. The
caller still reads the exact active rows. Blocks never cross a routing head.
"""
from __future__ import annotations
import math

WIDTHS = (1, 2, 4, 8, 16, 32, 64)


def rank(counts, capacity, width, *, cap=1.):
    """Use saturated coverage plus log frequency to break dense-block ties."""
    if width not in WIDTHS or capacity<0 or not cap>0:
        raise ValueError("Invalid MAGI-2 row block")
    if capacity==0 or not counts:
        return []
    if width==1:
        return sorted(sorted(counts,key=lambda i:(-counts[i],i))[:capacity])
    scores={}
    for i,n in counts.items():
        if not 0<=i<4096 or n<=0:
            raise ValueError("Expected positive active expert counts")
        base=i-i%width
        scores[base]=scores.get(base,0.)+min(n,cap)+.03*math.log1p(n)
    selected=[]
    for base in sorted(scores,key=lambda i:(-scores[i],i)):
        selected.extend(j for j in range(base,base+width)if j in counts)
        if len(selected)>=capacity:
            break
    return sorted(selected[:capacity])
