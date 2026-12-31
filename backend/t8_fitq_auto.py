# SPDX-License-Identifier: Apache-2.0
"""One FITQ sampling session. Respect both the planner and the user's optional RAM cap."""
import logging

GIB = 1024**3
MIN_CACHE = 7 * GIB
START_MARGIN = 12 * GIB
LOW_WATER = 8 * GIB
RECOVER_TO = 10 * GIB
log = logging.getLogger(__name__)


def budget(planned, available):
    """The graph planner has already left room for the desktop and active codecs.

    Another graph can start after planning. Re-read usable RAM (including Windows
    commit limits) before creating either the core cache or the expert tables.
    Never enlarge an explicit budget, even if other work has since finished.
    """
    return max(0, min(planned, available - START_MARGIN))


def admit(cache):
    from .weights import _available_ram
    available = _available_ram()
    planned = cache.remaining
    limit = budget(planned, available)
    cache.remaining = limit
    cache.fitq_auto_info = {
        "fitq_auto_available_bytes": available,
        "fitq_auto_planned_bytes": planned,
        "fitq_auto_limit_bytes": limit,
        "fitq_auto_released_bytes": 0,
        "fitq_auto_released_layers": 0,
    }
    log.info("T8 FITQ 自动内存，可用 %.2f GiB，权重缓存上限 %.2f GiB。%s",
             available/GIB, limit/GIB,
             "优先常驻连续专家。" if limit >= MIN_CACHE else "低内存，仅使用主干优先策略。")
    return limit


def trim(cache, staging):
    """Release optional CPU rows at a safe step boundary under external pressure.

    A frozen cache never grows again this run. The next bank request remains
    backed by its original file. Existing core, scale and GPU tensors are not
    touched. Reader exit drains the transfer queue before the next step.
    """
    info = getattr(cache, "fitq_auto_info", None)
    if not info or not cache.frozen or not cache.row_layers:
        return 0
    from .weights import _available_ram
    available = _available_ram()
    if available >= LOW_WATER:
        return 0
    queue = getattr(staging, "pending_fills", None)
    if queue is not None and any(queue.pending):
        return 0
    freed = 0
    for key in reversed(tuple(cache.row_layers)):
        row = cache.row_layers[key]
        if row.rotation is not None or row.device_rows is not None:
            continue
        amount = row.size
        if not 0 < amount <= cache.ram_used:
            continue
        del cache.row_layers[key]
        del row
        cache.ram_used -= amount
        info["fitq_auto_released_layers"] += 1
        freed += amount
        if available + freed >= RECOVER_TO:
            break
    if freed:
        info["fitq_auto_released_bytes"] += freed
        log.info("T8 FITQ 可用内存降至 %.2f GiB，释放 %.2f GiB 专家缓存，后续按需读取。",
                 available/GIB, freed/GIB)
    return freed
