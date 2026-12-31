"""Windows overlapped file reads, cleanup and staged CPU retry coverage."""
from contextlib import ExitStack, contextmanager
import ctypes
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_io, t8_overlapped as win, weights


PAGE = 4096


def aligned(n):
    buf = bytearray(n + PAGE)
    shift = -ctypes.addressof(ctypes.c_char.from_buffer(buf)) % PAGE
    return memoryview(buf)[shift:shift + n]


class BackendControls(unittest.TestCase):
    def test_opt_in_and_request_bounds(self):
        with patch.dict(os.environ, MAGI2_T8_WIN_READINTO="1", MAGI2_T8_WIN_UNBUFFERED="0"):
            os.environ.pop("MAGI2_T8_WIN_OVERLAPPED", None)
            with patch.object(t8_io.sys, "platform", "win32"):
                self.assertFalse(t8_io.windows_overlapped())
                self.assertFalse(t8_io.windows_uncached())
                os.environ["MAGI2_T8_WIN_OVERLAPPED"] = "1"
                self.assertTrue(t8_io.windows_overlapped())
                self.assertTrue(t8_io.windows_uncached())
                os.environ["MAGI2_T8_WIN_READINTO"] = "0"
                self.assertFalse(t8_io.windows_overlapped())
            os.environ["MAGI2_T8_WIN_READINTO"] = "1"
            with patch.object(t8_io.sys, "platform", "linux"):
                self.assertFalse(t8_io.windows_overlapped())
            for option in ("", "invalid", "128", "-8", "8", "16", "32"):
                os.environ["MAGI2_T8_WIN_IO_MIB"] = option
                for size, default in ((32, 8), (64, 32)):
                    selected = int(option) if option in ("8", "16", "32") else default
                    self.assertEqual(t8_io._request_size(size * 1024**2 + PAGE), selected * 1024**2)

    def test_staging_success_buffered_retry_and_full_mapping_repair(self):
        for failure in (None, "async", "both"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "tiny.safetensors"
                packed = torch.arange(8 * 128 * 64).to(torch.int8).view(8, 128, 64)
                scale = torch.arange(8 * 128).float().view(8, 128)
                meta = torch.tensor(list(b'{"format":"convrot_w4a4","num_experts":8}'), dtype=torch.uint8)
                save_file({"bank.weight": packed, "bank.weight_scale": scale, "bank.comfy_quant": meta}, path)
                with self._staged(path, failure) as (reader, shard, calls):
                    for first, last in ((1, 5), (2, 6), (3, 7)):
                        batches, _ = reader._stage((first, last))
                        for q, s in batches:
                            torch.testing.assert_close(q, packed[first:last], atol=0, rtol=0)
                            torch.testing.assert_close(s, scale[first:last], atol=0, rtol=0)
                    self.assertEqual(shard.overlapped, failure is None)
                    self.assertEqual(shard.failed, failure == "both")
                    self.assertEqual(len(calls), 1 if failure else 3)
                    self.assertEqual(len(calls[0]), 4)
                self.assertFalse(shard._handles)
                self.assertIsNone(shard._async_file)
                self.assertFalse(reader._fds)

    @staticmethod
    @contextmanager
    def _staged(path, failure, *, native=False):
        real_empty = torch.empty
        calls = []

        def fake_pin(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        class FakeReader:
            def __init__(self, filename):
                self.file = open(filename, "rb")
                self.fd = self.file.fileno()

            def close(self):
                self.file.close()

            def read_many(self, view, spans, chunk):
                calls.append(spans)
                for pos, nb, offset in spans:
                    if failure:
                        view[pos:pos + nb] = b"X" * nb
                        raise OSError("simulated partial write")
                    self.file.seek(offset)
                    view[pos:pos + nb] = self.file.read(nb)

        with ExitStack() as stack:
            stack.enter_context(patch.object(weights, "_LIBC_PREAD", None))
            stack.enter_context(patch.object(weights, "windows_readinto", return_value=True))
            stack.enter_context(patch.object(t8_io, "windows_overlapped", return_value=True))
            stack.enter_context(patch.object(t8_io, "windows_uncached", return_value=True))
            if not native:
                stack.enter_context(patch.object(win, "OverlappedFile", FakeReader))
            if failure == "both":
                stack.enter_context(patch.object(t8_io, "_read_exact", side_effect=OSError("retry failed")))
            handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            bank = weights.Matrix(handle, "bank", (8, 128, 128), source=path)
            reader = weights.BankReader(bank, bank, "cpu", True)
            reader.stream = Mock()
            reader._on_device = False
            stack.enter_context(patch("torch.empty", side_effect=fake_pin))
            stack.enter_context(patch("torch.cuda.device"))
            stack.enter_context(patch("torch.cuda.stream"))
            stack.enter_context(reader)
            yield reader, reader._fds[str(path)], calls

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_real_unaligned_safetensors_through_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "真实分片.safetensors"
            gen = torch.Generator(device="cpu").manual_seed(302)
            packed = torch.randint(-128, 128, (8, 128, 64), generator=gen, dtype=torch.int8)
            scale = torch.randn(8, 128, generator=gen)
            meta = torch.tensor(list(b'{"format":"convrot_w4a4","num_experts":8}'), dtype=torch.uint8)
            save_file({"bank.weight": packed, "bank.weight_scale": scale, "bank.comfy_quant": meta}, path)
            with self._staged(path, None, native=True) as (reader, shard, _):
                for first, last in ((0, 2), (3, 7), (4, 8)):
                    batches, _ = reader._stage((first, last))
                    self.assertIsNotNone(shard._async_file)
                    self.assertTrue(shard.overlapped)
                    for q, s in batches:
                        torch.testing.assert_close(q, packed[first:last], atol=0, rtol=0)
                        torch.testing.assert_close(s, scale[first:last], atol=0, rtol=0)
            self.assertIsNone(shard._async_file)


@unittest.skipUnless(os.name == "nt", "Windows only")
class RealOverlappedReads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "小分片.bin"
        self.data = (bytes(range(251)) * 500)[:24 * PAGE + 33]
        self.path.write_bytes(self.data)

    def reader(self):
        with patch.dict(os.environ,MAGI2_T8_NATIVE_IO="0"):
            reader = win.OverlappedFile(self.path)
        self.addCleanup(reader.close)
        return reader

    def test_native_sparse_reads_eof_and_reuse(self):
        if win._native_reader() is None:
            self.skipTest("Optional Windows worker was not built")
        with patch.dict(os.environ,MAGI2_T8_NATIVE_IO="1"):
            reader = win.OverlappedFile(self.path)
        self.addCleanup(reader.close)
        self.assertIsNotNone(reader._native)
        view=aligned(32*PAGE)
        for i in range(9):
            slots=[(j*2*PAGE,PAGE,(i+j*5)%24*PAGE) for j in range(16)]
            reader.read_many(view,slots,PAGE)
            for dst,count,pos in slots:
                self.assertEqual(view[dst:dst+count],self.data[pos:pos+count])
                self.assertEqual(view[dst+PAGE:dst+2*PAGE],bytes(PAGE))
            # A short first read must retire all later writes before retry.
            with self.assertRaises(OSError):
                reader.read_many(view,[(0,PAGE,24*PAGE),*slots[1:]],PAGE)
        reader.read_many(view,[(0,23*PAGE,0)],2*PAGE)
        self.assertEqual(view[:23*PAGE],self.data[:23*PAGE])
        self.assertEqual(reader.native_calls,10)

    def test_wrap_slots_check_offsets_and_close(self):
        reader = self.reader()
        view = aligned(19 * PAGE)
        spans = [(0, 9 * PAGE, 12 * PAGE), (10 * PAGE, 9 * PAGE, PAGE)]
        with patch.object(win, "_read", wraps=win._read) as submit:
            reader.read_many(view, spans, PAGE)
            self.assertEqual(submit.call_count, 18)
        self.assertEqual(view[:9 * PAGE], self.data[12 * PAGE:21 * PAGE])
        self.assertEqual(view[9 * PAGE:10 * PAGE], bytes(PAGE))
        self.assertEqual(view[10 * PAGE:], self.data[PAGE:10 * PAGE])
        with self.assertRaises(ValueError):
            reader.read_many(view, [(0, PAGE, 1)], PAGE)
        with self.assertRaises(ValueError):
            reader.read_many(view, [(0, PAGE, 0), (0, PAGE, PAGE)], PAGE)
        with self.assertRaises(ValueError):
            reader.read_many(view, [(19 * PAGE, PAGE, 0)], PAGE)
        with self.assertRaises(OSError):
            reader.read_many(view, [(0, PAGE, 24 * PAGE)], PAGE)
        with patch.object(win, "_close_handle", wraps=win._close_handle) as release:
            reader.close()
            reader.close()
            self.assertEqual(release.call_count, 8)
        self.assertIsNone(reader.fd)
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_failed_request_cancels_and_drains_prior_writes(self):
        reader = self.reader()
        real = win._read
        view = aligned(5 * PAGE)

        def issue(*args):
            if submit.call_count == 4:
                ctypes.set_last_error(87)
                return False
            return real(*args)

        with (patch.object(win, "_read", side_effect=issue) as submit,
              patch.object(win, "_cancel", wraps=win._cancel) as cancel,
              patch.object(win, "_wait", wraps=win._wait) as wait):
            with self.assertRaises(OSError):
                reader.read_many(view, [(0, len(view), 0)], PAGE)
            cancel.assert_called_once_with(reader.handle, None)
            self.assertEqual(wait.call_count, 3)
        reader.read_many(view, [(0, len(view), PAGE)], PAGE)
        self.assertEqual(view, self.data[PAGE:6 * PAGE])

    def test_offsets_across_four_gib_and_rejected_short_completion(self):
        reader = self.reader()
        seen = []

        def issue(handle, address, size, count, pointer):
            request = ctypes.cast(pointer, win._request_ptr).contents
            seen.append((request.offset_high, request.offset))
            return True

        def wait(handle, pointer, count, block):
            ctypes.cast(count, win._count_ptr)[0] = PAGE - 1
            return True

        # Simulate the 4 GiB boundary of W_gate_up without allocating a
        # large file or trusting a successful call with too few bytes.
        with (patch.object(win, "_read", side_effect=issue),
              patch.object(win, "_wait", side_effect=wait),
              patch.object(win, "_cancel") as cancel,
              self.assertRaisesRegex(OSError, "Short overlapped read")):
            reader.read_many(aligned(2 * PAGE), [(0, 2 * PAGE, 2**32 - PAGE)], PAGE)
        self.assertEqual(seen, [(0, 2**32 - PAGE), (1, 0)])
        cancel.assert_called_once()

    def test_failed_fd_adoption_releases_native_handle(self):
        with (patch.object(win.msvcrt, "open_osfhandle", side_effect=OSError("fd exhausted")) as adopt,
              patch.object(win, "_close_handle", wraps=win._close_handle) as close,
              self.assertRaisesRegex(OSError, "fd exhausted")):
            win.OverlappedFile(self.path)
        close.assert_called_once_with(adopt.call_args.args[0])

    def test_setup_failure_releases_fd_and_events(self):
        original = win._event

        def event(*args):
            if create.call_count == 4:
                ctypes.set_last_error(8)
                return None
            return original(*args)

        with (patch.object(win, "_event", side_effect=event) as create,
              patch.object(win, "_close_handle", wraps=win._close_handle) as release,
              patch.object(win.os, "close", wraps=win.os.close) as close):
            with self.assertRaises(OSError):
                win.OverlappedFile(self.path)
            self.assertEqual(release.call_count, 3)
            self.assertEqual(close.call_count, 1)

    def test_real_shard_replacement_rejected(self):
        with patch.dict(os.environ, MAGI2_T8_WIN_OVERLAPPED="1", MAGI2_T8_WIN_READINTO="1"):
            shard = t8_io.WindowsShard(self.path, self.path.stat())
            self.addCleanup(shard.close)
            self.path.write_bytes(self.data[:4 * PAGE])
            with self.assertLogs(t8_io.__name__, "WARNING"), self.assertRaises(OSError):
                shard.read_many(aligned(PAGE), [(0, PAGE, 0)])
            self.assertTrue(shard.failed)
            self.assertIsNone(shard._async_file)


if __name__ == "__main__":
    unittest.main()
