"""Exercise the real Windows unbuffered file handles with small CPU buffers."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import io
import mmap
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from backend import t8_direct


BLOCK = 4096


def aligned_buffer(size=BLOCK):
    storage = bytearray(size + BLOCK - 1)
    skip = -ctypes.addressof(ctypes.c_ubyte.from_buffer(storage)) % BLOCK
    return memoryview(storage)[skip:skip + size]


@unittest.skipUnless(os.name == "nt", "Windows CreateFileW required")
class DirectReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "权重 shard.bin"
        self.data = (bytes(range(251)) * 80)[:4 * BLOCK + 37]
        self.path.write_bytes(self.data)

    def test_read_only_file_with_existing_mapping(self):
        self.path.chmod(stat.S_IREAD)
        try:
            with self.path.open("rb") as source, mmap.mmap(
                source.fileno(), 0, access=mmap.ACCESS_READ
            ) as mapped, patch.object(
                t8_direct, "_create_file", wraps=t8_direct._create_file
            ) as create, t8_direct.open_uncached(self.path) as file:
                self.assertIsInstance(file, io.FileIO)
                self.assertTrue(file.readable() and file.seekable())
                self.assertFalse(file.writable())
                self.assertFalse(os.get_inheritable(file.fileno()))
                self.assertTrue(os.path.samestat(os.fstat(file.fileno()), self.path.stat()))
                self.assertEqual(os.fstat(file.fileno()).st_size, len(self.data))
                self.assertEqual(create.call_args.args[1], 0x80000000)  # GENERIC_READ
                self.assertEqual(create.call_args.args[5], 0x20000000)  # NO_BUFFERING
                buf = aligned_buffer(2 * BLOCK)
                self.assertEqual(file.seek(BLOCK), BLOCK)
                self.assertEqual(file.readinto(buf), len(buf))
                self.assertEqual(buf, mapped[BLOCK:3 * BLOCK])
            self.assertTrue(file.closed)
        finally:
            self.path.chmod(stat.S_IWRITE)
        self.assertEqual(self.path.read_bytes(), self.data)
        self.path.unlink()

    def test_partial_last_sector(self):
        with t8_direct.open_uncached(str(self.path)) as file:
            buf = aligned_buffer()
            file.seek(4 * BLOCK)
            self.assertEqual(file.readinto(buf), 37)
            self.assertEqual(buf[:37], self.data[-37:])
            file.seek(5 * BLOCK)
            self.assertEqual(file.readinto(buf), 0)

    def test_concurrent_readers_have_independent_positions(self):
        barrier = threading.Barrier(4, timeout=10)

        def read(index):
            with t8_direct.open_uncached(self.path) as file:
                buf = aligned_buffer()
                file.seek(index * BLOCK)
                barrier.wait()
                self.assertEqual(file.readinto(buf), BLOCK)
                self.assertEqual(file.tell(), (index + 1) * BLOCK)
                self.assertEqual(buf, self.data[index * BLOCK:(index + 1) * BLOCK])
                return file.fileno()

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(len(set(pool.map(read, range(4)))), 4)

    def test_open_existing_only(self):
        missing = self.path.with_name("missing.bin")
        with self.assertRaises(FileNotFoundError) as error:
            t8_direct.open_uncached(missing)
        self.assertEqual(error.exception.filename, str(missing))
        self.assertFalse(missing.exists())

    def test_failed_fd_adoption_closes_native_handle(self):
        with patch.object(
            t8_direct.msvcrt, "open_osfhandle", side_effect=OSError("fd exhausted")
        ) as adopt, patch.object(
            t8_direct, "_close_handle", wraps=t8_direct._close_handle
        ) as close, self.assertRaisesRegex(OSError, "fd exhausted"):
            t8_direct.open_uncached(self.path)
        close.assert_called_once_with(adopt.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
