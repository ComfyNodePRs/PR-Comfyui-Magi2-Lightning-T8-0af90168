import struct
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from backend import t8_qwen_io as io


class QwenIO(unittest.TestCase):
    def test_skip_only_tokenizer_arrays(self):
        types = SimpleNamespace(STRING=8, ARRAY=9, UINT32=4, INT32=5, FLOAT32=6)
        def string(x):
            return struct.pack("<Q", len(x)) + x
        for key, kind, data in [
            (b"tokens", 8, string("你".encode()) + string(b"cat")),
            (b"merges", 8, string(b"A B") + string(b"")),
            (b"token_type", 5, struct.pack("<ii", 2, -1)),
            (b"scores", 6, struct.pack("<ff", 2., -1.)),
        ]:
            raw = b"123" + string(b"tokenizer.ggml." + key) + struct.pack("<IIQ", 9, kind, 2) + data
            self.assertEqual(io._skip_vocab(raw + b"extra", 3, types), len(raw))
            self.assertIsNone(io._skip_vocab(raw.replace(b"tokenizer", b"something"), 3, types))
            with self.assertRaises(ValueError):
                io._skip_vocab(raw[:-1], 3, types)
        with self.assertRaises(ValueError):
            io._skip_vocab(b"GGUF", 3, types)

    def test_stream_layout_rejects_missing_or_scattered_weights(self):
        def block(name, offset, size):
            return SimpleNamespace(name=name, data_offset=offset, n_bytes=size)
        tensors = {1: block("blk.0.a", 120, 256), 2: block("blk.0.b", 376, 512)}
        self.assertEqual(io.layout(tensors, 1, 8192), [(0, 4096)])
        self.assertIsNone(io.layout(tensors, 2, 8192))
        self.assertIsNone(io.layout(tensors, 1, 1024))
        tensors[3] = block("blk.0.c", 32 * 1024**2, 5)
        self.assertIsNone(io.layout(tensors, 1, 48*1024**2))

    def test_preread_tensor_exact_views_and_fallback(self):
        for kind, dtype in (("F16", np.float16), ("F32", np.float32), ("Q4_K", np.uint8)):
            raw = np.arange(20, dtype=dtype).reshape(4, 5)
            tensor = SimpleNamespace(data=raw.copy(), tensor_type=SimpleNamespace(name=kind),
                                     data_offset=88, n_bytes=raw.nbytes)
            packed = torch.tensor(list(b"12345678"+raw.tobytes()+b"more"), dtype=torch.uint8)
            region = io.tensor_data(tensor, (80, packed), {"Q4_K"})
            self.assertTrue(torch.equal(region, torch.from_numpy(raw)))
            self.assertIs(io.tensor_data(tensor, None, {"Q4_K"}), tensor.data)
            self.assertIs(io.tensor_data(tensor, (89, packed), {"Q4_K"}), tensor.data)
            self.assertIs(io.tensor_data(tensor, (80, packed[:12]), {"Q4_K"}), tensor.data)
