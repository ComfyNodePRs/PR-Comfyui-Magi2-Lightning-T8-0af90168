"""CPU-only bitwise tests for the optional AVX2 ConvRot unpacker."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import t8_native
from backend.t8_native import convrot


def reference(packed, scales):
    # Build the expected result independently of backend.weights.unpack, which
    # can itself dispatch to the binary when this test is run after compilation.
    raw = packed.to(torch.int32)
    even = ((raw & 15) ^ 8) - 8
    odd = raw >> 4
    levels = torch.stack((even, odd), -1).flatten(-2)
    return (levels.float() * scales.unsqueeze(-1)).bfloat16()


class ConvRotDispatch(unittest.TestCase):
    def test_missing_library_falls_back(self):
        from backend.weights import unpack

        q = torch.arange(-25, 25, dtype=torch.int8).reshape(5, 10)
        s = torch.linspace(-1.25, 1.25, 5)
        with patch.object(t8_native, "_library", return_value=None):
            self.assertIsNone(convrot(q, s))
            result = unpack("convrot_w4a4", (q, s))
        self.assertTrue(torch.equal(result.view(torch.int16), reference(q, s).view(torch.int16)))

    def test_unsupported_layouts_do_not_enter_native_code(self):
        q = torch.zeros((2, 5, 32), dtype=torch.int8)
        s = torch.ones(2, 5)
        cases = [
            (q.to(torch.uint8), s), (q, s.half()), (q, s[..., :3]), (q, s[..., None]),
            (q[..., ::2], s), (q, s.T.contiguous().T),
            (q, s.clone().requires_grad_()), (q[:0], s[:0]),
            (q.unsqueeze(0), s.unsqueeze(0)), (q[0, 0], s[0, 0]),
        ]
        with patch.object(t8_native, "_library", side_effect=AssertionError("invalid native call")):
            for packed, scales in cases:
                with self.subTest(shape=packed.shape, dtype=packed.dtype, scales=scales.shape):
                    self.assertIsNone(convrot(packed, scales))


class NativeConvRotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if t8_native._library() is None:
            raise unittest.SkipTest("Build the optional native library on an AVX2/F16C CPU to test the kernel.")

    def parity(self, packed, scales):
        actual = convrot(packed, scales)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.device.type, "cpu")
        self.assertTrue(actual.is_contiguous())
        expected = reference(packed, scales)
        self.assertEqual(actual.shape, expected.shape)
        # Numeric equality alone would miss signed-zero errors.
        torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)

    def test_all_256_bytes_and_round_to_even(self):
        s = torch.tensor([0.0, -0.0, 1.0, -2.125, 1 + 1 / 256, 1 + 3 / 256,
                          -(1 + 1 / 256), 2.0**-120, torch.finfo(torch.float32).max])
        q = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8).repeat(len(s), 1)
        self.parity(q, s)
        self.parity(torch.zeros_like(q), s)

    def test_random_matrices_tails_and_offset_starts(self):
        gen = torch.Generator(device="cpu").manual_seed(318)
        for n in (1, 2, 15, 31, 32, 33, 63, 64, 65, 253, 256, 1024):
            with self.subTest(packed_width=n):
                # Offset a contiguous view by one element to catch aligned load assumptions.
                q = torch.randint(-128, 128, (17 * n + 1,), dtype=torch.int8, generator=gen)[1:].view(17, n)
                s = torch.randn(18, generator=gen)[1:]
                self.parity(q, s)

    def test_expert_dimensions_and_parallel_rows(self):
        gen = torch.Generator(device="cpu").manual_seed(789)
        for shape in ((3, 5, 17), (3, 512, 1024)):
            with self.subTest(shape=shape):
                packed = torch.randint(-128, 128, shape, dtype=torch.int8, generator=gen)
                scales = torch.randn(shape[:-1], generator=gen)
                self.parity(packed, scales)

    def test_c_abi_rejects_invalid_dimensions(self):
        fn = t8_native._library().t8_convrot
        self.assertEqual(fn(None, None, None, 0, 2), 0)
        self.assertNotEqual(fn(None, None, None, 1, 2), 0)
        q = torch.zeros((1, 1), dtype=torch.int8)
        s = torch.ones((1,), dtype=torch.float32)
        y = torch.zeros((1, 2), dtype=torch.bfloat16)
        for rows, width in ((-1, 2), (1, -2), (1, 1), (1, 3)):
            with self.subTest(rows=rows, width=width):
                self.assertNotEqual(fn(q.data_ptr(), s.data_ptr(), y.data_ptr(), rows, width), 0)


if __name__ == "__main__":
    unittest.main()
