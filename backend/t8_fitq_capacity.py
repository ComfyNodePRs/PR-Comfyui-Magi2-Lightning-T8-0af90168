# SPDX-License-Identifier: Apache-2.0
"""Size the large-host FITQ cache from the original bank headers, without reading payloads."""
from pathlib import Path

GIB = 1 << 30
SCALES = 36 * 16 * 256 * (4096 + 512) * 4


def bank_sizes(core):
    """A planning hint only. Real allocations always check geometry and live headroom."""
    if core is None:
        return None
    from .weights import _tensor_offsets
    root = Path(core).parent
    sizes = {}
    try:
        for i in range(2, 38):
            path = root / f"moe_layer_{i:02}.safetensors"
            st = path.stat()
            offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            if not offsets:
                return None
            widths = set()
            for h in range(16):
                parts = []
                for kind in ("w13", "w2"):
                    stem = f"block.layers.{i}.mlp.heads.{h}.{kind}."
                    lo, hi = offsets[stem + "streams"]
                    if hi <= lo or (hi - lo) % 256:
                        return None
                    parts.append((hi - lo) // 256)
                    a, b = offsets[stem + "s_row"]
                    if b - a != 256 * 4 * (4096 if kind == "w13" else 512):
                        return None
                widths.add(tuple(parts))
            if len(widths) != 1:
                return None
            total = 4096 * sum(widths.pop())
            if not 0 < total <= st.st_size:
                return None
            sizes[str(path)] = total
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None
    return sizes


def apportion(budget, sizes):
    """Return a bounded, fair byte allowance. Small banks return unused space to larger banks."""
    if budget < 0 or not sizes or any(n <= 0 for n in sizes.values()):
        raise ValueError("Invalid FITQ expert budget")
    remaining = budget
    result = {}
    for key, size in sorted(sizes.items(), key=lambda item: item[1]):
        part = min(size, remaining // (len(sizes) - len(result)))
        result[key] = part
        remaining -= part
    return result


def cap_holdback(cache, source, withheld):
    # The smallest supported 1.35bpw layer uses 1.625 GiB of codes.
    # Below this threshold the equal per-layer plan cannot waste a whole
    # layer. Keep the small-host path free of extra stat and header reads.
    if withheld < 58 * GIB:
        return withheld
    sizes = bank_sizes(source)
    if not sizes:
        return withheld
    cache.fitq_bank_sizes = sizes
    scales = 0 if getattr(cache, "vram_remaining", 0) >= SCALES else SCALES
    return min(withheld, sum(sizes.values()) + scales)
