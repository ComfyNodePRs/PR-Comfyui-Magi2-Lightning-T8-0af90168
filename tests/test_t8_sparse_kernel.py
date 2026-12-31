"""Check grouped 64-token sparse attention, with an explicit zero-value sink."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from backend import t8_sparse_kernel as sparse

try:
    from triton.runtime.interpreter import InterpretedFunction
except (ImportError, OSError, RuntimeError):
    InterpretedFunction = None


def inputs(n, heads=4, groups=2, dim=32, keep=None):
    gen = torch.Generator(device="cpu").manual_seed(73)
    q = torch.randn(n, heads, dim, generator=gen).bfloat16()
    k = torch.randn(n, groups, dim, generator=gen).bfloat16()
    v = torch.randn(n, groups, dim, generator=gen).bfloat16()
    sinks = torch.linspace(-6, 7, heads)
    tiles = (n + 63) // 64
    # Distinct unsorted choices per KV head and query block.
    indices = torch.rand(groups, tiles, tiles, generator=gen).argsort(-1)
    return q, k, v, sinks, indices[..., :keep].int().contiguous()


def reference(q, k, v, sinks, indices):
    n, heads, dim = q.shape
    ratio = heads // k.shape[1]
    query = q.float().transpose(0, 1)
    key, value = (x.float().transpose(0, 1).repeat_interleave(ratio, 0) for x in (k, v))
    scores = (query @ key.transpose(-1, -2)) * dim**-0.5
    if indices.shape[-1] != indices.shape[1]:
        blocks = torch.zeros((*indices.shape[:2], indices.shape[1]), dtype=torch.bool)
        blocks.scatter_(2, indices.long(), True)
        mask = blocks.repeat_interleave(ratio, 0).repeat_interleave(64, 1).repeat_interleave(64, 2)
        scores.masked_fill_(~mask[:, :n, :n], -torch.inf)
    logits = torch.cat((scores, sinks[:, None, None].expand(-1, n, 1)), dim=2)
    return (logits.softmax(-1)[..., :-1] @ value).transpose(0, 1)


def centroid_fixture(heads=4, groups=2, dim=32, *, all_selected=False):
    # Three eligible tiles, one protected full tile, one partial tile.
    q, k, v, sinks, dense = inputs(259, heads, groups, dim)
    means = []
    for tensor in (k, v):
        mean = tensor[::64][:3].transpose(0, 1).contiguous().clone()
        tensor[:192].copy_(mean.transpose(0, 1).repeat_interleave(64, 0))
        means.append(mean)
    chosen = (torch.arange(groups * 5, dtype=torch.int32) % 3).view(groups, 5, 1)
    suffix = torch.tensor([4, 3], dtype=torch.int32).expand(groups, 5, 2)
    selected = dense if all_selected else torch.cat((chosen, suffix), dim=-1)
    omitted = torch.ones((groups, 5, 3), dtype=torch.bool)
    if all_selected:
        omitted.zero_()
    else:
        omitted.scatter_(2, chosen.long(), False)
    return (q, k, v, sinks, selected), (*means, omitted), dense


class SparseKernel(unittest.TestCase):
    def test_valid_layouts_and_cpu_fallback(self):
        q, k, v, sinks, indices = inputs(129)
        before = q.clone()
        self.assertTrue(sparse._compatible(q, k, v, sinks, indices, q))
        self.assertTrue(sparse._compatible(q, k, v, sinks, indices, torch.empty_like(q)))
        self.assertFalse(sparse.try_sparse(q, k, v, sinks, indices, q))
        torch.testing.assert_close(q, before, atol=0, rtol=0)

    def test_centroid_layout_and_fallback(self):
        data, centroids, _ = centroid_fixture()
        q = data[0]
        key, value, omit = centroids
        self.assertTrue(sparse._compatible(*data, q, centroids))
        self.assertFalse(sparse.try_sparse(*data, q, centroids=centroids))
        for invalid in ((key, value), (key, value, omit.int()), (key.float(), value, omit),
                        (key, value[:1], omit), (key, value, omit.transpose(1, 2)),
                        (key.repeat(1, 2, 1), value.repeat(1, 2, 1), omit.repeat(1, 1, 2)),
                        (q.view(-1)[:key.numel()].view_as(key), value, omit)):
            self.assertFalse(sparse._compatible(*data, q, invalid))

    def test_reject_unsafe_shapes_and_output_aliases(self):
        q, k, v, sinks, ids = inputs(129)
        storage = torch.empty(130, *q.shape[1:], dtype=q.dtype)
        for args in (
            (storage[:129], k, v, sinks, ids, storage[1:]),
            (q, k, v, sinks, ids.long(), q),
            (q, k, v, sinks.half(), ids, q),
            (q, k, v, sinks, ids[..., :0], q),
            (q, k, v, sinks, ids.repeat(1, 1, 2), q),
            (q, k, v, sinks, ids.transpose(1, 2), q),
            (q, k[:128], v[:128], sinks, ids, q),
            (q, k, v, sinks, ids, q.float()),
            (q, q, q, sinks, ids.repeat(2, 1, 1), q),
        ):
            self.assertFalse(sparse._compatible(*args))

    @unittest.skipUnless(InterpretedFunction and sparse.triton, "Requires the Triton CPU interpreter")
    def test_cpu_interpreter(self):
        if os.environ.get("TRITON_INTERPRET") != "1":
            # The nested reduction helpers must also be interpreted. Triton
            # binds these at import time, so isolate this test in a child.
            env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="-1",
                       T8_MAGI2_TEST_CUDA="0", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
                 "-p", Path(__file__).name, "-k", "test_cpu_interpreter"],
                cwd=Path(__file__).resolve().parents[1], env=env, text=True,
                capture_output=True, timeout=120, errors="replace")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        # Some versions of the CPU interpreter treat BF16 dot operands as
        # uint16. Use the same kernel with FP32 views of rounded BF16 inputs.
        kernel = InterpretedFunction(sparse._sparse_attention.fn)
        for n, heads, groups, dim, keep in (
            (1, 2, 1, 16, None), (63, 2, 2, 17, None), (64, 2, 1, 64, None),
            (65, 4, 2, 128, None), (129, 4, 2, 32, 2), (195, 4, 1, 64, 1),
        ):
            with self.subTest(n=n, dim=dim, keep=keep):
                q, k, v, sinks, idx = inputs(n, heads, groups, dim, keep)
                if n == 1:
                    sinks[:] = torch.tensor([1000.0, -1000.0])
                expected = reference(q, k, v, sinks, idx)
                storage = torch.full((n + 1, heads, dim), float("nan"))
                query = storage[:n].copy_(q.float())
                out = query if n % 2 else torch.empty_like(query)
                tiles, budget = idx.shape[1:]
                width = max(16, sparse.triton.next_power_of_2(dim))
                kernel[(heads * tiles,)](query, k.float(), v.float(), sinks, idx, out,
                                         n, tiles, budget, heads, groups, dim, width)
                torch.testing.assert_close(out, expected, atol=3e-6, rtol=3e-5)
                self.assertTrue(storage[-1].isnan().all())

        for all_selected in (False, True):
            with self.subTest(all_selected=all_selected):
                data, (key, value, omit), dense = centroid_fixture(all_selected=all_selected)
                q, k, v, sinks, idx = data
                expected = reference(q, k, v, sinks, dense)
                query = q.float()
                kernel[(20,)](query, k.float(), v.float(), sinks, idx, query, len(q),
                              5, idx.shape[2], 4, 2, 32, 32, key.float(), value.float(),
                              omit.byte(), 3, True)
                torch.testing.assert_close(query, expected, atol=3e-6, rtol=3e-5)

        # A nonzero contribution only from the 65th centroid exercises the
        # second pass, an all-zero first batch of values and a partial tile.
        n = 65 * 64 + 1
        q = torch.zeros((n, 1, 16))
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        v[64 * 64:-1] = 1
        key = torch.zeros((1, 65, 16))
        value = key.clone()
        value[:, -1] = 1
        idx = torch.tensor([0, 65], dtype=torch.int32).expand(1, 66, 2).contiguous()
        omit = torch.ones((1, 66, 65), dtype=torch.uint8)
        omit[:, :, 0] = 0
        kernel[(66,)](q, k, v, torch.zeros(1), idx, q, n, 66, 2, 1, 1, 16, 16,
                      key, value, omit, 65, True)
        torch.testing.assert_close(q, torch.full_like(q, 64 / (n + 1)), atol=1e-7, rtol=1e-6)

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA") == "1" and sparse.triton
                         and not torch.version.hip and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+ with Triton")
    @torch.inference_mode()
    def test_cuda(self):
        for n, keep in ((1, None), (64, None), (129, None), (197, 2)):
            with self.subTest(n=n, keep=keep):
                data = inputs(n, 64, 8, 128, keep)
                expected = reference(*data)
                q, k, v, sinks, idx = (x.cuda() for x in data)
                for reuse in (False, True):
                    out = q if reuse else torch.empty_like(q)
                    self.assertTrue(sparse.try_sparse(q, k, v, sinks, idx, out))
                    torch.testing.assert_close(out.float().cpu(), expected, atol=0.016, rtol=0.016)
        for all_selected in (False, True):
            with self.subTest(centroids=True, all_selected=all_selected):
                data, means, dense = centroid_fixture(64, 8, 128, all_selected=all_selected)
                expected = reference(*data[:-1], dense)
                tensors = tuple(x.cuda() for x in data)
                centroids = tuple(x.cuda() for x in means)
                out = tensors[0]
                self.assertTrue(sparse.try_sparse(*tensors, out, centroids=centroids))
                torch.testing.assert_close(out.float().cpu(), expected, atol=0.016, rtol=0.016)


if __name__ == "__main__":
    unittest.main()
