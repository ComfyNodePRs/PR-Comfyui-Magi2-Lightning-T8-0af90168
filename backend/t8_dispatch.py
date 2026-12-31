"""Small exact set partition for up to twelve streamed Euler trajectories.

The longest trajectory fixes the number of scans. Within this horizon, assign
each remaining grid to a lane where it can run consecutively. One lane needs
at most the largest of its items' token counts. Minimize the sum of these
upper bounds, then the number of lanes. This is not a prediction of VRAM.
"""
from __future__ import annotations

from functools import lru_cache


def offsets(steps, tokens, shared):
    if not (2 <= len(steps) == len(tokens) <= 12 and
            all(type(t) is int and t > 0 for t in tokens) and
            all(type(n) is int and 1 <= n <= 25 for n in steps)):
        raise ValueError("Invalid per-shot token counts or grids")
    # In compare mode all versions of each prompt already took their first
    # interval in the shared scan. They can wait independently from here on.
    durations = [n-int(shared) for n in steps]
    horizon = max(durations)
    size = 1 << len(durations)
    active = sum(1 << j for j, count in enumerate(durations) if count)
    if not active or min(d for d in durations if d)*2 > horizon:
        return (0,)*len(steps)
    length, peak = [0]*size, [0]*size
    for mask in range(1, size):
        bit = mask & -mask
        j, prev = bit.bit_length()-1, mask ^ bit
        length[mask] = length[prev] + durations[j]
        peak[mask] = max(peak[prev], tokens[j])

    @lru_cache(maxsize=None)
    def solve(mask):
        if length[mask] <= horizon:
            return peak[mask], 1, (mask,)
        first = mask & -mask
        rest = subset = mask ^ first
        best = None
        # Enforcing membership of one item removes permutations of lanes.
        while True:
            group = first | subset
            if length[group] <= horizon:
                cost, lanes, assignment = solve(mask ^ group)
                choice = (cost + peak[group], lanes+1, (group, *assignment))
                if best is None or choice < best:
                    best = choice
            if not subset:
                break
            subset = (subset-1) & rest
        return best

    _, _, groups = solve(active)
    solve.cache_clear()
    result = [0]*len(steps)
    for group in groups:
        elapsed = 0
        jobs = [j for j in range(len(steps)) if group & (1 << j)]
        for j in sorted(jobs, key=lambda j: (-durations[j], j)):
            result[j] = elapsed
            elapsed += durations[j]
        if elapsed > horizon:
            raise RuntimeError("Overscheduled MAGI-2 trajectory")
    return tuple(result)
