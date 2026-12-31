"""Verify the optional CPU decoder against GGUF's independent numpy implementation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import t8_native


class NativeGguf(unittest.TestCase):
    def test_guard(self):
        raw = np.zeros((8, 144), dtype=np.uint8)
        target = torch.empty((8, 256), dtype=torch.bfloat16)
        with patch.object(t8_native, "_library", side_effect=AssertionError("invalid call")):
            alias = target.view(torch.uint8).numpy().reshape(-1)[:raw.size].reshape(raw.shape)
            self.assertFalse(t8_native.gguf_into(alias, "Q4_K", target))
            for r, k, t in ((raw[:, :-1], "Q4_K", target), (raw, "Q4_K", target[:-1]),
                            (raw, "Q4_K", target.T), (raw, "Q4_K", target.float()),
                            (raw, "Q4_K", target.clone().requires_grad_()), (raw, "Q3_K", target),
                            (raw.view(np.int8), "Q4_K", target), (raw, "Q6_K", target)):
                self.assertFalse(t8_native.gguf_into(r, k, t))

    def test_parity(self):
        if t8_native._library() is None:
            self.skipTest("Build the optional AVX2 CPU extension first")
        import gguf
        rng = np.random.default_rng(71)
        for kind, (stride, width) in t8_native._QUANTS.items():
            for n in (1, 37, 16385):
                raw = rng.integers(0, 256, n * stride + 1, dtype=np.uint8)[1:].reshape(n, stride)
                # Keep scales finite while spanning signs, subnormals and a wide range of exponents.
                for pos in {"Q8_0": [1], "Q6_K": [209]}.get(kind, [1, 3]):
                    raw[:, pos] &= 0xfb
                dst = torch.empty((n, width), dtype=torch.bfloat16)
                self.assertTrue(t8_native.gguf_into(raw, kind, dst))
                ref = torch.from_numpy(gguf.dequantize(raw, getattr(gguf.GGMLQuantizationType, kind)))
                with self.subTest(kind=kind, blocks=n):
                    torch.testing.assert_close(dst.view(torch.int16), ref.bfloat16().view(torch.int16),
                                               atol=0, rtol=0)
