"""Exercise Windows readinto on CPU, including a simulated pinned transfer."""
import io
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_io, weights


class WindowsReaderTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise synchronous cursors even when a developer
        # runs them from a shell configured for the overlapped backend.
        settings = patch.dict(os.environ, MAGI2_T8_WIN_OVERLAPPED="0", MAGI2_T8_WIN_UNBUFFERED="0")
        settings.start()
        self.addCleanup(settings.stop)

    def test_windows_controls(self):
        with patch.object(t8_io.sys, "platform", "win32"), patch.dict(os.environ):
            os.environ.pop("MAGI2_T8_WIN_READINTO", None)
            os.environ.pop("MAGI2_T8_WIN_READAHEAD", None)
            self.assertTrue(t8_io.windows_readinto())
            self.assertFalse(weights.supports_readahead())
            os.environ["MAGI2_T8_WIN_READINTO"] = "0"
            self.assertFalse(t8_io.windows_readinto())
            for value, expected in (("2", 2), ("30", 4), ("-1", 0), ("bad", 0)):
                os.environ["MAGI2_T8_WIN_READAHEAD"] = value
                self.assertEqual(t8_io.windows_readahead_workers(), expected)
                self.assertEqual(weights.supports_readahead(), bool(expected))

    def test_partial_interrupted_and_short_reads(self):
        class ShortReader(io.BytesIO):
            interrupt = True

            def readinto(self, view):
                if self.interrupt:
                    self.interrupt = False
                    raise InterruptedError()
                return super().readinto(view[:2])

        file = ShortReader(b"xx0123456")
        dst = bytearray(7)
        t8_io._read_exact(file, memoryview(dst), 2)
        self.assertEqual(dst, b"0123456")
        with self.assertRaises(OSError):
            t8_io._read_exact(file, memoryview(dst), 3)

    def test_concurrent_independent_cursors_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.bin"
            data = bytes(range(251)) * 512
            path.write_bytes(data)
            shard = t8_io.WindowsShard(path, path.stat())
            barrier = threading.Barrier(4, timeout=10)

            def read(worker):
                dst = bytearray(1503)
                barrier.wait()
                for offset in range(worker * 17001, worker * 17001 + 23000, 377):
                    shard.readinto(memoryview(dst), offset)
                    self.assertEqual(dst, data[offset:offset + len(dst)])

            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(read, range(4)))
                handles = list(shard._handles)
                self.assertEqual(len(handles), 4)
            finally:
                shard.close()
            self.assertTrue(all(file.closed for file in handles))
            path.unlink()

    def test_replaced_file_disables_direct_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.bin"
            path.write_bytes(b"original")
            shard = t8_io.WindowsShard(path, path.stat())
            path.write_bytes(b"unexpected replacement")
            with self.assertLogs(t8_io.__name__, "WARNING"), self.assertRaises(OSError):
                shard.readinto(memoryview(bytearray(3)), 0)
            self.assertTrue(shard.failed)
            self.assertFalse(shard._handles)
            shard.close()

    def _stage_int4(self, path, fail):
        generator = torch.Generator().manual_seed(9)
        packed = torch.randint(-128, 128, (8, 2048, 512), dtype=torch.int8, generator=generator)
        scale = torch.rand((8, 2048), generator=generator)
        meta = torch.tensor(list(b'{"format":"convrot_w4a4","num_experts":8}'), dtype=torch.uint8)
        save_file({"b.weight": packed, "b.weight_scale": scale, "b.comfy_quant": meta}, path)
        real_empty = torch.empty
        real_read = t8_io._read_exact

        def fake_pin(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        def read(file, view, offset):
            if fail and len(view) > 64 * 1024:
                view[:5] = b"error"
                raise OSError("simulated slice failure")
            return real_read(file, view, offset)

        with (patch.object(weights, "_LIBC_PREAD", None),
              patch.object(weights, "windows_readinto", return_value=True),
              patch.object(weights, "_staging_copy_workers", return_value=4),
              safe_open(path, framework="pt", device="cpu") as handle):
            bank = weights.Matrix(handle, "b", (8, 2048, 1024), source=path)
            reader = weights.BankReader(bank, bank, "cpu", True)
            reader.stream = Mock()
            reader._on_device = False
            with (patch("torch.empty", side_effect=fake_pin),
                  patch("torch.cuda.device"), patch("torch.cuda.stream"),
                  patch.object(t8_io, "_read_exact", side_effect=read) as calls,
                  reader):
                shard = reader._fds[str(path)]
                staged, _ = reader._stage((2, 6))
                self.assertTrue(calls.called)
                self.assertEqual(shard.failed, fail)
                for group in staged:
                    self.assertTrue(torch.equal(group[0], packed[2:6]))
                    self.assertTrue(torch.equal(group[1], scale[2:6]))
            self.assertFalse(reader._fds)
            self.assertFalse(shard._handles)

    def test_threaded_int4_staging_and_mapped_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.safetensors"
            self._stage_int4(path, False)
            path.unlink()
            with self.assertLogs(t8_io.__name__, "WARNING"):
                self._stage_int4(path, True)
            path.unlink()

    def test_aligned_window_and_eof(self):
        for start in (0, 1, 377, 4095, 8192):
            for off in (0, 8, 57, 2376, 4095, 9000):
                for size in (1, 8192, 71359):
                    pos, base, file_start, count = t8_io.sector_window(start, size, off, 1 << 22)
                    self.assertTrue(base >= start and pos >= base)
                    self.assertEqual(pos - base, off - file_start)
                    self.assertEqual((base | file_start | count) & 4095, 0)
                    self.assertLessEqual(pos+size, base+count)
                    self.assertLess(base+count, pos+size+4096)
        self.assertIsNone(t8_io.sector_window(0, 18, 8192, 8210))

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_unbuffered_staging_parity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MAGI2_T8_WIN_UNBUFFERED="1"):
            self._stage_int4(Path(tmp) / "unaligned.safetensors", False)


if __name__ == "__main__":
    unittest.main()
