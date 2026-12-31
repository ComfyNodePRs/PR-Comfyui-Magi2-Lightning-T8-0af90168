"""Bounded read-ahead of contiguous expert weights during attention.

No speculative routing. The actual sorted spans are sliced from the early
transfers after routing. The regular BankReader owns the CUDA stream, the
two pinned slabs and the one FIFO producer throughout the layer.
"""
import os

from .weights import BankReader, _cuda_headroom, _GIB
from .t8_io import windows_overlapped


def allowance(device, rows, profile="system"):
    try:
        requested = (int(os.getenv("MAGI2_T8_AHEAD_MIB", "0")) if profile == "system"
                     else 1152 if windows_overlapped(profile) else 0)
    except ValueError:
        return 0
    if requested <= 0 or rows < 4096:
        return 0
    # Leave room for attention scratch and the shared and routed MLPs.
    spare = _cuda_headroom(device) - max(7 * _GIB, 3 * _GIB + rows * 144 * 1024) - rows*6144*2
    return max(0, min(min(2048,requested) * 1024**2, spare // 2))


class _Slice:
    """A consumer view. Several spans can be served by the same transfer."""
    def __init__(self, future, start, end):
        self.source = future
        self.rows = slice(start,end)

    def result(self):
        groups, ready = self.source.result()
        return tuple([part[self.rows] for part in group] for group in groups), ready

    def cancel(self):
        # __exit__ drains all source transfers, including unused ones.
        return True


class AheadReader(BankReader):
    def prime(self, batch, allowance_bytes):
        self._early = {}
        self._failure = None
        self._width = batch
        if not self.pool or not self._fds:
            return False
        size = self.gate.shape[0]
        nbytes = sum(t.nbytes // size for m in (self.gate, self.down) for t in m.parts)
        # Allow a page of alignment for each component and cap the number
        # of outstanding transfers independently of the memory budget.
        stride = nbytes * batch + 4096 * (len(self.gate.parts) + len(self.down.parts))
        count = min(size // batch, allowance_bytes // stride, 32)
        for first in range(0, count * batch, batch):
            self._early[first] = self.pool.submit(self._prime_batch, (first, first + batch))
        return bool(self._early)

    def _prime_batch(self, span):
        # One producer owns the slabs. Stop submitting I/O after an error.
        if self._failure is not None:
            raise RuntimeError("MAGI-2 earlier expert transfer failed") from self._failure
        try:
            return super()._stage(span)
        except BaseException as exc:
            self._failure = exc
            raise

    def _submit(self, span):
        # Return the existing promise immediately. Requeuing the view would
        # serialize the first expert behind all outstanding later transfers.
        if self._failure is not None:
            raise self._failure
        begin, end = span
        first = begin // self._width * self._width
        for offset in list(self._early):
            if offset < first and self._early[offset].done():
                self._early[offset].result()
                del self._early[offset]
        future = self._early.get(first)
        if future is None or end > first + self._width:
            return super()._submit(span)
        return _Slice(future, begin-first, end-first)

    def __exit__(self, *exc):
        # The worker can still be taking slices. Finish it before releasing
        # either the primed views or the source file handles.
        early = getattr(self, "_early", {})
        try:
            self._drain_pending()
            pending = [f for f in reversed(list(early.values())) if not f.cancel()]
            for future in pending:
                future.exception()
            if getattr(self, "_failure", None) is not None and not exc[0]:
                raise self._failure
        finally:
            early.clear()
            super().__exit__(*exc)


def frozen_rows(gate, down, size, profile, staging):
    """Borrow completed, fixed hot rows before routing a long dense clip.

    The producer can start while attention is running. A hit must refer
    to the exact same source, offsets and slots that set_routes will use.
    There must be no outstanding fill, eviction, update or lazy allocation.
    """
    if (os.getenv("MAGI2_T8_EARLY_HOT", "0") != "1" or profile != "windows_nvme"
            or size < 8192 or os.getenv("MAGI2_T8_GATHER", "1") == "0"
            or os.getenv("MAGI2_T8_PACK_DIR")):
        return None
    owner = getattr(gate, "row_owner", None)
    fitq = getattr(gate,"fmt",None) == "fitq2"
    if (not owner or owner is not getattr(down, "row_owner", None)
            or not owner.frozen or owner.rotate_rows
            or not (getattr(owner,"fitq_row_bytes",0) if fitq else owner.row_limit)
            or not gate._file_parts or not down._file_parts
            or gate.shape[0] != 4096 or down.shape[0] != 4096):
        return None
    queue = getattr(staging, "pending_fills", None)
    if queue is not None and any(queue.pending):
        return None
    if fitq:
        from .t8_fitq import _geometry
        left,right = _geometry(gate),_geometry(down)
        if not left or not right or left[0]!=right[0] or left[1]==right[1]:
            return None
        layout = {left[1]:left[2],right[1]:right[2]}
    else:
        from .t8_hot_rows import GATE, DOWN
        left, right = gate._file_parts[0], down._file_parts[0]
        if (not left or not right or left[0] != right[0]
                or left[2] != GATE or right[2] != DOWN):
            return None
        layout = {GATE:left[1],DOWN:right[1]}
    rows = owner.row_layers.get(left[0])
    if (not rows or rows.rotation is not None or rows.device_rows is not None
            or rows.offsets != layout or rows.saved.keys() != layout.keys()
            or not rows.table or any(keys != rows.table.keys() for keys in rows.saved.values())):
        return None
    for bank in (gate, down):
        st = bank._source_stat
        if st is None or rows.identity != (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns):
            return None
    return rows


def start(stack, layer, options, hidden, staging, on_consumed):
    if not (hidden.is_cuda and options.prefetch and staging is not None):
        return None
    moe = getattr(layer.mlp, "moe_mlp", None)
    if moe is None or moe.num_experts % options.experts_per_batch:
        return None
    gate, down = moe.source_W_gate_up, moe.source_W_down
    reader_type = AheadReader
    if gate.fmt == "fitq2" and gate.fmt == down.fmt:
        # Each head is an independent file extent. Stay inside it when
        # borrowing prefetched rows. Preserve the ordinary FITQ sign output.
        if (len(hidden)<8192 or options.io_profile!="windows_nvme"
                or os.getenv("MAGI2_T8_FITQ_AHEAD","1")=="0"
                or os.getenv("MAGI2_T8_PACK_DIR") or moe.num_experts!=256
                or not (gate._file_parts or down._file_parts)
                or any(len(m.parts)!=32 or any(t.ndim<1 or t.shape[0]!=256 for t in m.parts)
                       for m in (gate,down))):
            return None
        from .t8_fitq import PrefetchReader
        reader_type = PrefetchReader
    elif (gate.fmt != "convrot_w4a4" or gate.fmt != down.fmt or
          not (gate._file_parts or down._file_parts) or
          any(t.ndim < 1 or t.shape[0] != gate.shape[0] for m in (gate, down) for t in m.parts)):
        return None
    rows = None
    if getattr(gate,"row_owner",None) is not None:
        rows = frozen_rows(gate, down, len(hidden), options.io_profile, staging)
        if rows is None:
            return None
    budget = allowance(hidden.device,len(hidden),options.io_profile)
    if not budget:
        return None
    reader = stack.enter_context(reader_type(gate,down,hidden.device,True,staging,
                                             on_consumed=on_consumed))
    reader._rows = rows
    from .t8_gather import window
    setting = window(options)
    batch = int(setting) if setting in ("128", "256") else options.experts_per_batch
    if reader.prime(batch,budget):
        staging.primed_batches += len(reader._early)
        return reader
    return None
