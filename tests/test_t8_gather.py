"""Exact selective reads, including non-sector-aligned safetensors payloads."""
from pathlib import Path
from unittest.mock import patch
import os
import random
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_gather, t8_cache_io, weights, t8_io


class GatherTests(unittest.TestCase):
    def test_slow_batch_diagnostics_do_not_change_reads(self):
        slab = weights.PinnedStaging("windows_nvme")
        size = 16*1024**2
        for duration in (.3,.2,.01,.2,.25):
            slab.account_read(size,duration)
        self.assertEqual(slab.slow_batches,4)
        self.assertFalse(slab._warned_read)
        with self.assertLogs("backend.weights",level="WARNING") as log:
            for duration in (.3,.01,.4,.3,.2):
                slab.account_read(size,duration)
        self.assertEqual(len(log.records),1)
        self.assertEqual(slab.direct_bytes,size*10)
        self.assertAlmostEqual(slab.read_seconds,2.17)
        self.assertAlmostEqual(slab.slow_seconds,2.15)
        self.assertEqual(slab.slow_batches,8)
        slab.clear()

    def test_transfer_runs_use_true_offsets_and_keep_scales(self):
        d = 512*1024
        start, shift = 616, 616
        down = start+8*d+16384
        end = down+8*d
        inputs = [[(True,start,8*d,None,(8,512,1024),None),
                   (True,start+8*d,1024,None,(8,32),None)],
                  [(False,0,0,None,None,None),(True,down,8*d,None,(8,512,1024),None)]]
        active = (8,((0,2),(5,7)))
        result = t8_gather.transfer_runs(inputs,active,shift,end)
        self.assertEqual(result,[(start,start+2*d),(start+5*d,start+7*d),
                                 (start+8*d,down+2*d),(down+5*d,down+7*d)])
        for bad in [None,(0,()),(8,((1,4),(2,3))),(8,((0,9),)),(8,((0,8),))]:
            self.assertIsNone(t8_gather.transfer_runs(inputs,bad,shift,end))
        self.assertIsNone(t8_gather.transfer_runs(inputs,active,shift+1,end))
        self.assertIsNone(t8_gather.transfer_runs(inputs,active,shift,end-1))

    def test_broader_io_preserves_kernel_order_and_offsets(self):
        class Reader:
            def __init__(self):
                self.gate = [torch.arange(16*3).view(16,3), torch.arange(16)]
                self.down = [torch.arange(16*5).view(16,5), torch.arange(16)+72]
            def set_routes(self, windows):
                self.windows = windows
            def batches(self, intervals):
                for start,end in intervals:
                    yield [v[start:end] for v in self.gate], [v[start:end] for v in self.down]

        reader=Reader()
        schedule = [
            (0,1,3,[3,5],0,8), (0,5,6,[7],8,15), (0,7,8,[1],15,16),
            (1,8,12,[3,0,2,2],0,7), (1,13,15,[4,4],7,15),
        ]
        expected=list(reader.batches([(row[1],row[2]) for row in schedule]))
        for limit,n_windows in ((4,4),(7,2),(8,2),(16,2)):
            got=list(t8_gather.io_batches(reader,schedule,limit))
            self.assertEqual(len(reader.windows),n_windows)
            self.assertEqual(len(got),len(expected))
            if n_windows==2:
                self.assertEqual(reader.windows[0],(0,1,8,[3,5,0,0,7,0,1],0,16))
            for (a,b),(c,d) in zip(got,expected):
                for x,y in zip(a+b,c+d):
                    self.assertTrue(torch.equal(x,y))
                    self.assertEqual(x.data_ptr(),y.data_ptr())

    def test_bad_expert_intervals(self):
        row=(0,1,3,[1,2],0,3)
        for schedule,limit in (([row],1),([row,row],8),([row,(0,5,6,[1],1,2)],16),
                               ([(0,1,3,[2],0,2)],4),([],0),([],257)):
            with self.assertRaises(ValueError):
                t8_gather.io_plan(schedule,limit)

    def test_rows_keep_offsets(self):
        rng = random.Random(516)
        for n in (1, 8, 64):
            for lead in (0, 8, 152, 4095):
                for _ in range(30):
                    counts = [rng.choice([0, 0, 1, 7, 21]) for _ in range(n)]
                    if not any(counts):
                        counts[0] = 1
                    stride = 8192
                    size = n * stride + (4096 if lead else 0)
                    active = t8_gather.runs(counts)
                    spans = t8_gather.read_windows(8192, size, 4096, 8192 + lead, n * stride, active)
                    previous = 8192
                    for dst, length, offset in spans:
                        self.assertGreaterEqual(dst, previous)
                        self.assertEqual(dst - offset, 4096)
                        self.assertEqual((dst | offset | length) & 4095, 0)
                        previous = dst + length
                    self.assertLessEqual(previous, 8192 + size)
                    for i, count in enumerate(counts):
                        pos = 8192 + lead + i * stride
                        self.assertEqual(bool(count), any(a <= pos and pos + stride <= a + b for a, b, _ in spans))

    def test_unusual_layout_reads_whole_span(self):
        base = (4096, 16384, 0)
        for active in (None, (2, ()), (4, ((0, 2), (1, 3))), (4, ((0, 8),))):
            self.assertEqual(t8_gather.read_windows(*base, 4096, 16384, active), [base])
        self.assertEqual(t8_gather.read_windows(*base, 4100, 7000, (2, ((0, 1),))), [base])

    def test_partial_read_preserves_active_experts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expert.safetensors"
            a = torch.randint(-128, 128, (8, 256, 512), dtype=torch.int8)
            b = torch.arange(128*1024, dtype=torch.int32).to(torch.uint8)
            save_file({"a": a, "z": b}, path)
            st = path.stat()
            start, end = weights._tensor_offsets(str(path), st.st_size, st.st_mtime_ns)["a"]
            counts = [1, 0, 2, 2, 0, 0, 1, 2]
            active = t8_gather.runs(counts)
            real_empty = torch.empty

            def cpu_alloc(*args, **kwargs):
                kwargs.pop("pin_memory", None)
                return real_empty(*args, **kwargs)

            def emulate(view, windows):
                with path.open("rb") as f:
                    for pos, size, off in windows:
                        f.seek(off)
                        view[pos:pos+size] = f.read(size)
            fd = t8_io.WindowsShard(path, st, "windows_nvme")
            fd.overlapped = fd.uncached = True
            staging = weights.PinnedStaging("windows_nvme")
            from unittest.mock import Mock
            try:
                with (patch("torch.cuda.stream"), patch("torch.cuda.device"),
                      patch("torch.empty", side_effect=cpu_alloc),
                      patch.object(fd, "read_many", side_effect=emulate)):
                    out, _ = staging.stage_to(([a],), "cpu", Mock(), file_specs=([(str(path), start, end-start)],),
                                              fds={str(path):fd}, active=active)
                    self.assertGreater(staging.skipped_bytes, a[0].nbytes*2)
                    for i, count in enumerate(counts):
                        if count:
                            self.assertTrue(torch.equal(out[0][0][i], a[i]))
                with (patch("torch.cuda.stream"), patch("torch.cuda.device"),
                      patch("torch.empty", side_effect=cpu_alloc),
                      patch.object(fd, "read_many", side_effect=OSError("test"))):
                    out, _ = staging.stage_to(([a],), "cpu", Mock(), file_specs=([(str(path), start, end-start)],),
                                              fds={str(path):fd}, active=active)
                    self.assertTrue(torch.equal(out[0][0], a))
                    self.assertEqual(staging.overlapped_retries, 1)
            finally:
                fd.close()
                staging.clear()

    @unittest.skipUnless(os.name == "nt", "Windows OVERLAPPED direct cache read")
    def test_direct_cache_and_eof(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blocks.safetensors"
            a = torch.randn(1024, 1024, dtype=torch.bfloat16)
            b = torch.arange(128*1024, dtype=torch.int32).to(torch.uint8)
            save_file({"a": a, "z": b}, path)
            st = path.stat()
            spans = weights._tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            with safe_open(path, framework="pt", device="cpu") as handle:
                buf = t8_cache_io.load_tensor(path, st, spans["a"], handle.get_tensor("a"))
                self.assertIsNotNone(buf)
                self.assertTrue(torch.equal(buf, a))
                self.assertIsNone(t8_cache_io.load_tensor(path, st, (0, 30), a))
                self.assertIsNone(t8_cache_io.load_tensor(path, st, spans["z"], b))
                with patch.object(t8_io.WindowsShard, "read_many", side_effect=OSError("test")):
                    self.assertIsNone(t8_cache_io.load_tensor(path, st, spans["a"], a))
