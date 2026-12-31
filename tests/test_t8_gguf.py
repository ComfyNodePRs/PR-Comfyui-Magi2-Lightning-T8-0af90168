"""Packed GGML block conformance and bounds checks, using CPU data by default."""
import os
import unittest

import numpy as np
import torch

from backend import qwen_gguf, t8_gguf

try:
    import gguf
except ImportError:
    gguf = None

try:
    from triton.runtime.interpreter import InterpretedFunction
except (ImportError, OSError, RuntimeError):
    InterpretedFunction = None


def _blocks(kind, count):
    size, _ = t8_gguf._BLOCKS[kind]
    # Force a non-aligned source address to exercise bytewise scale loads.
    rng = np.random.default_rng(202612)
    raw = rng.integers(0, 256, size=count * size + 1, dtype=np.uint8)[1:].reshape(count, size)
    # Cover negative, subnormal, zero, high and nonintegral finite half factors.
    factors = np.resize(np.array([0x3101, 0x0001, 0xB1BE, 0x03FF, 0x8000, 0, 0x7BFF],
                                 dtype="<u2"), count).view(np.uint8).reshape(count, 2)
    if kind == "Q6_K":
        raw[:, -2:] = factors
    else:
        raw[:, :2] = factors
        if kind in ("Q4_K", "Q5_K"):
            raw[:, 2:4] = factors[::-1]
    return torch.from_numpy(raw)


class GGUFDecoder(unittest.TestCase):
    def test_cpu_returns_false_and_preserves_destination(self):
        for kind, (_, width) in t8_gguf._BLOCKS.items():
            x = _blocks(kind, 3)
            for dtype in (torch.float32, torch.bfloat16):
                y = torch.full((1, 3 * width), -11, dtype=dtype)
                self.assertTrue(t8_gguf._compatible(x, kind, y))
                self.assertFalse(t8_gguf.try_unpack_gguf(x, kind, y))
                self.assertTrue((y == -11).all())

    def test_reject_incomplete_blocks_and_unsupported_layouts(self):
        x = _blocks("Q4_K", 2)
        y = torch.empty(2, 256)
        for invalid in (
                (x, "Q2_K", y), (x, "Q4_K", y.T), (x.T, "Q4_K", y),
                (x, "Q4_K", y.half()), (x.view(torch.int8), "Q4_K", y),
                (x.flatten()[:-1], "Q4_K", y), (x, "Q4_K", y.flatten()[:-1]),
                (x[:0], "Q4_K", y[:0]), (x[:1], "Q4_K", y), (x, "Q4_K", y.clone().requires_grad_())):
            self.assertFalse(t8_gguf._compatible(*invalid))

    def test_reject_overlapping_storage(self):
        y = torch.zeros(256, dtype=torch.bfloat16)
        packed = y.view(torch.uint8)[:144]
        self.assertFalse(t8_gguf._compatible(packed, "Q4_K", y))

    @unittest.skipUnless(gguf, "Requires the gguf reference decoder")
    def test_original_against_gguf(self):
        for kind, (size, width) in t8_gguf._BLOCKS.items():
            qtype = gguf.GGMLQuantizationType[kind]
            self.assertEqual(gguf.GGML_QUANT_SIZES[qtype], (width, size))
            x = _blocks(kind, 37)
            expected = torch.from_numpy(gguf.dequantize(x.numpy(), qtype))
            torch.testing.assert_close(qwen_gguf._unpack(x, kind), expected, rtol=0, atol=0)

    @unittest.skipUnless(InterpretedFunction and t8_gguf.triton, "Requires Triton's CPU interpreter")
    def test_triton_cpu_interpreter(self):
        # The interpreter truncates native BF16 stores on some Triton releases.
        # Exercise the actual FP32 kernel and compare after PyTorch rounds both
        # results. Offline compilation separately checks the PTX BF16 conversion.
        kernel = InterpretedFunction(t8_gguf._decode_rows.fn)
        for kind, (_, width) in t8_gguf._BLOCKS.items():
            for count in (1, 2, 17, 37):
                with self.subTest(kind=kind, blocks=count):
                    x = _blocks(kind, count)
                    expected = qwen_gguf._unpack(x, kind)
                    data = torch.full((count * width + 2,), 7654.0)
                    out = data[1:-1].reshape(count, width)
                    rows = out.numel() // 32
                    grid = (t8_gguf.triton.cdiv(rows, t8_gguf._ROWS),)
                    kernel[grid](x, out, rows, kind, t8_gguf._ROWS)
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)
                    torch.testing.assert_close(out.bfloat16(), expected.bfloat16(), rtol=0, atol=0)
                    self.assertEqual((float(data[0]), float(data[-1])), (7654.0, 7654.0))

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA") == "1" and t8_gguf.triton
                         and not torch.version.hip and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+ with Triton")
    def test_cuda(self):
        for kind, (_, width) in t8_gguf._BLOCKS.items():
            x = _blocks(kind, 37).to("cuda")
            ref = qwen_gguf._unpack(x, kind)
            for dtype in (torch.float32, torch.bfloat16):
                out = torch.empty((37, width), device="cuda", dtype=dtype)
                self.assertTrue(t8_gguf.try_unpack_gguf(x, kind, out))
                torch.testing.assert_close(out, ref.to(dtype), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
