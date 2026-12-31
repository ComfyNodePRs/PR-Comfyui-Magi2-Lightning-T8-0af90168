# SPDX-License-Identifier: Apache-2.0
"""Small stand-in for the known-header Windows FITQ core. No model or GPU needed."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import hashlib
import os
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_pinned_core as pinned
from backend import t8_win_maps as maps


class PinnedCoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "core.safetensors"
        self.tensors = {
            "a": torch.arange(9, dtype=torch.float32).view(3, 3),
            "b": torch.arange(524300).to(torch.bfloat16).reshape(4, -1),
            "c": torch.arange(113, dtype=torch.int32),
            "d": torch.tensor([255, 5, 7], dtype=torch.uint8),
        }
        save_file(self.tensors, self.path, metadata={"role": "core"})
        data = self.path.read_bytes()
        n = int.from_bytes(data[:8], "little")
        settings = patch.object(pinned, "_HEADERS", {len(data): (n, hashlib.sha256(data[:8+n]).hexdigest())})
        settings.start()
        self.addCleanup(settings.stop)

    def make_full(self):
        self.tensors.update({"v" + str(i): torch.tensor([i], dtype=torch.int32)
                             for i in range(1428)})
        save_file(self.tensors, self.path, metadata={"role": "core"})
        data = self.path.read_bytes()
        n = int.from_bytes(data[:8], "little")
        pinned._HEADERS[len(data)] = (n, hashlib.sha256(data[:8+n]).hexdigest())

    def test_other_names_lengths_headers_and_opt_out(self):
        self.assertIsNone(pinned.try_open(self.path.with_name("else.safetensors")))
        with patch.dict(os.environ, {"MAGI2_T8_PINNED_CORE": "0"}):
            self.assertIsNone(pinned.try_open(self.path))
        size = self.path.stat().st_size
        with patch.object(pinned, "_HEADERS", {size: (pinned._HEADERS[size][0], "0" * 64)}):
            self.assertIsNone(pinned.try_open(self.path))
        with patch.object(pinned, "_HEADERS", {size+5: pinned._HEADERS[size]}):
            self.assertIsNone(pinned.try_open(self.path))

    def test_bad_count_closes_file(self):
        with patch.dict(os.environ, {"MAGI2_T8_PINNED_CORE": "1"}):
            with self.assertRaises(ValueError):
                pinned.try_open(self.path)
        self.path.unlink()

    def test_real_safetensors_and_independent_views(self):
        self.make_full()
        with patch.dict(os.environ, {"MAGI2_T8_PINNED_CORE": "1"}):
            with pinned.try_open(self.path) as r, safe_open(self.path, framework="pt") as ordinary:
                self.assertEqual(r.keys(), ordinary.keys())
                self.assertEqual(r.metadata(), ordinary.metadata())
                for k in ("a", "b", "c", "d"):
                    self.assertEqual(r.get_slice(k).get_dtype(), ordinary.get_slice(k).get_dtype())
                    self.assertEqual(r.get_slice(k).get_shape(), ordinary.get_slice(k).get_shape())
                    self.assertTrue(torch.equal(r.get_tensor(k), ordinary.get_tensor(k)))
                self.assertTrue(torch.equal(r.get_slice("a")[1:], self.tensors["a"][1:]))
                original = r.get_tensor("b")
                original.zero_()
                self.assertTrue(torch.equal(r.get_tensor("b"), self.tensors["b"]))
                with self.assertRaises(KeyError):
                    r.get_slice("missing")
                self.assertEqual(len(r._specs), 1432)
            self.assertTrue(r._fh.closed)
            self.assertEqual(float(original[0, 2]), 0)
            del original

    def test_concurrent_small_reads(self):
        self.make_full()
        with patch.dict(os.environ, {"MAGI2_T8_PINNED_CORE": "1"}), pinned.try_open(self.path) as r:
            keys = ["v" + str(i) for i in range(125)] * 4
            with ThreadPoolExecutor(max_workers=6) as pool:
                values = list(pool.map(r.get_tensor, keys))
            for key, t in zip(keys, values):
                self.assertTrue(torch.equal(self.tensors[key], t))

    def test_no_full_open_and_bounded_offsets(self):
        self.make_full()
        with patch.dict(os.environ, {"MAGI2_T8_PINNED_CORE": "1"}), patch.object(maps, "enabled", return_value=True):
            with patch.object(maps, "safe_open", side_effect=AssertionError("full mapping")):
                self.assertEqual(maps.header_info(self.path), ({"role": "core"}, 1432))
                with maps.core(self.path) as r:
                    self.assertIsInstance(r, maps._Slices)
                    for k in ("a", "b", "c", "d"):
                        self.assertTrue(torch.equal(r.get_tensor(k), self.tensors[k]))
                with patch("backend.weights._tensor_offsets", return_value={"a": (1, 2)}):
                    with self.assertRaises(ValueError), maps.core(self.path):
                        pass


if __name__ == "__main__":
    unittest.main()
