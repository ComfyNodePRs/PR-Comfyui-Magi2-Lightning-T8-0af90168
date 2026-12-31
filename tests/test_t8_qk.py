"""INT8 QK attention checked against explicit PyTorch logits and a sink."""
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from backend import t8_qk as qk
from backend.t8_sparse_select import centroids, select_blocks

try:
    from triton.runtime.interpreter import InterpretedFunction
except (ImportError, OSError, RuntimeError):
    InterpretedFunction = None


def _case(mode, n=259, heads=4, groups=2, dim=128):
    gen = torch.Generator(device="cpu").manual_seed(43)
    q = torch.randn(n, heads, dim, generator=gen).bfloat16()
    k = (torch.randn(n, groups, dim, generator=gen)
         + 3 * torch.randn(1, groups, dim, generator=gen)).bfloat16()
    v = torch.randn(n, groups, dim, generator=gen).bfloat16()
    sinks = torch.linspace(-4, 8, heads)
    if n == 1:
        sinks[0], sinks[-1] = 1000.0, -1000.0
    if mode == "sink":
        # Centered K is zero. In original coordinates every head has
        # N equal logits and a sink worth exactly N more such logits.
        q.fill_(1)
        offsets = torch.arange(groups) % 2 * 4.0 - 2.0
        k.copy_(offsets[None, :, None])
        v.fill_(1)
        sinks = offsets.repeat_interleave(heads // groups) * math.sqrt(dim) + math.log(n)
    if mode == "dense":
        return q, k, v, sinks, None, None
    # Protect the first block and a final full block plus the partial tail.
    video = 3 * 64
    ids = select_blocks(q, k, video, 0.5, protected_prefix=17)
    means = centroids(k, v, ids, video) if mode != "sparse" else None
    return q, k, v, sinks, ids, means


def _roundtrip(x):
    """One signed symmetric scale per head per 64 rows, including short tails."""
    result = []
    for block in x.split(64):
        peak = block.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = block * (torch.full_like(peak, 127.0) / peak)
        codes = torch.trunc(z + 0.5 * torch.sign(z))
        result.append(codes * (peak / 127.0))
    return torch.cat(result)


def _reference(q, k, v, sinks, indices, means):
    n, heads, dim = q.shape
    groups = k.shape[1]

    def expand(x):
        return x.repeat_interleave(heads // groups, dim=0)

    # Restore the original key basis explicitly. This is independent of
    # the online kernel's shift of the sink and centroid running peak.
    mu = k.float().mean(0)
    query = q.float().transpose(0, 1)
    q8 = _roundtrip(q.float()).transpose(0, 1)
    k8 = expand(_roundtrip(k.float() - mu).transpose(0, 1))
    scores = q8 @ k8.transpose(1, 2)
    scores += (query * expand(mu)[:, None]).sum(-1, keepdim=True)
    scores *= dim ** -0.5
    values = expand(v.float().transpose(0, 1))
    if indices is not None:
        tiles = indices.shape[1]
        keep = torch.zeros(groups, tiles, tiles, dtype=torch.bool)
        keep.scatter_(2, indices.long(), True)
        mask = expand(keep).repeat_interleave(64, 1).repeat_interleave(64, 2)
        scores.masked_fill_(~mask[:, :n, :n], -torch.inf)
    if means is not None:
        km, vm, omitted = means
        logits = (query @ expand(km.float()).transpose(1, 2)) * dim ** -0.5
        active = expand(omitted).repeat_interleave(64, 1)[:, :n]
        logits.masked_fill_(~active, -torch.inf)
        scores = torch.cat((scores, logits + math.log(64)), dim=2)
        values = torch.cat((values, expand(vm.float())), dim=1)
    scores = torch.cat((scores, sinks[:, None, None].expand(-1, n, 1)), dim=2)
    return (scores.softmax(-1)[..., :-1] @ values).transpose(0, 1)


class QKAttention(unittest.TestCase):
    def test_cpu_fallback_preserves_query(self):
        for mode in ("dense", "sparse", "compensated"):
            with self.subTest(mode=mode):
                q, k, v, sinks, ids, means = _case(mode, dim=32)
                original = q.clone()
                self.assertFalse(qk.try_int8(q, k, v, sinks, ids, q, centroids=means))
                torch.testing.assert_close(q, original, atol=0, rtol=0)

    @unittest.skipUnless(InterpretedFunction and qk.triton, "Requires the Triton CPU interpreter")
    def test_cpu_interpreter(self):
        if os.environ.get("TRITON_INTERPRET") != "1":
            # All nested JIT functions must see the flag at import time.
            env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="-1",
                       T8_MAGI2_TEST_CUDA="0", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
                 "-p", Path(__file__).name, "-k", "test_cpu_interpreter"],
                cwd=Path(__file__).resolve().parents[1], env=env, text=True,
                capture_output=True, timeout=120, errors="replace")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        # Some interpreters use raw uint16 for BF16 dot. Promote BF16-rounded
        # inputs for PV and centroids, keeping the actual INT8 dot and scales.
        for mode, n, dim, reuse in (
            ("dense", 1, 32, False), ("dense", 129, 128, True),
            ("sparse", 259, 17, True), ("compensated", 259, 128, False),
            ("sink", 259, 32, True),
        ):
            with self.subTest(mode=mode, n=n, dim=dim):
                case = _case(mode, n=n, dim=dim)
                q, k, v, sinks, ids, means = case
                expected = _reference(*case)
                dense = ids is None
                if dense:
                    # The dense specialization must never read this placeholder.
                    ids = torch.full((k.shape[1], (n + 63) // 64, 1), -1, dtype=torch.int32)
                if means is not None:
                    means = (means[0].float(), means[1].float(), means[2])
                storage = torch.full((n + 1, *q.shape[1:]), float("nan"))
                out = storage[:n]
                query = out.copy_(q) if reuse else q.float()
                qk._launch(query, k.float(), v.float(), sinks, ids, out, means, dense=dense)
                torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-4)
                self.assertTrue(storage[-1].isnan().all())
                if mode == "sink":
                    torch.testing.assert_close(out, torch.full_like(out, 0.5), atol=2e-6, rtol=0)

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA") == "1" and qk.triton
                         and not torch.version.hip and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+ with Triton")
    @torch.inference_mode()
    def test_cuda(self):
        for mode in ("dense", "sparse", "compensated", "sink"):
            with self.subTest(mode=mode):
                case = _case(mode, heads=64, groups=8)
                expected = _reference(*case)
                q, k, v, sinks, ids, means = case
                q, k, v, sinks = q.cuda(), k.cuda(), v.cuda(), sinks.cuda()
                if ids is not None:
                    ids = ids.cuda()
                if means is not None:
                    means = tuple(x.cuda() for x in means)
                    self.assertFalse(qk.try_int8(q, k, v, sinks, None, q, centroids=means))
                for reuse in (False, True):
                    out = q if reuse else torch.empty_like(q)
                    self.assertTrue(qk.try_int8(q, k, v, sinks, ids, out, centroids=means))
                    actual = out.float().cpu()
                    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.016)
                    self.assertLess((actual - expected).norm().item(), 0.012 * expected.norm().item())
                    if mode == "sink":
                        torch.testing.assert_close(actual, torch.full_like(actual, 0.5), atol=0.004, rtol=0)


if __name__ == "__main__":
    unittest.main()
