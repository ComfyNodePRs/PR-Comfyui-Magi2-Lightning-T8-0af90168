"""Independent block routing, centroid attention and learned-sink checks."""
import math
import os
import unittest

import torch

from backend import t8_sol as sol


def _inputs(n, heads=4, groups=2):
    gen = torch.Generator(device="cpu").manual_seed(412)
    q, k, v = (torch.randn(n, h, 128, generator=gen).bfloat16() for h in (heads, groups, groups))
    return q, k, v, torch.linspace(-5.0, 9.0, heads)


def _signed_case():
    """Two opposing queries per KV head. Some nonlocal routes differ by head."""
    q, k, v, sinks = _inputs(9 * 64 + 7)
    q.zero_()
    q[:, :, 0] = torch.tensor([1, -1, 1, -1])
    k.zero_()
    for i, tile in enumerate(k.split(64)):
        tile[:, 0, 0] = i
        tile[:, 1, 0] = -i
        if len(tile) == 64:
            # Substantial within-block variation makes centroid and dense
            # attention distinguishable while leaving the means unchanged.
            tile[:32, :, 0] += 12
            tile[32:, :, 0] -= 12
    v[:9 * 64, :, 0] = torch.arange(9 * 64)[:, None] % 64 < 32
    return q, k, v, sinks


def _means(x):
    # Do not zero-pad the tail or give long blocks extra weight in the moments.
    return torch.stack([part.float().mean(0) for part in x.split(64)], dim=1).bfloat16()


def _routes(q, kmean, video_rows, tau, prefix):
    n, heads, dim = q.shape
    groups, tiles, _ = kmean.shape
    query = torch.stack([part.float().mean(0) for part in q.split(64)], dim=1)
    keys = kmean.float().repeat_interleave(heads // groups, dim=0)
    variance, mean = torch.var_mean(keys, dim=1, unbiased=False, keepdim=True)
    scale = math.log2(math.e) / math.sqrt(dim)
    proxy = (query @ keys.transpose(1, 2)) * scale
    center = (query * mean).sum(-1) * scale
    spread = ((query.square() * variance).sum(-1) * scale**2 + 1e-6).sqrt()
    exact = proxy > (center + tau * spread).unsqueeze(-1)
    tile = torch.arange(tiles)
    protected = (tile * 64 < prefix) | ((tile + 1) * 64 > video_rows) | (tile == (n - 1) // 64)
    neighbors = (tile[:, None] - tile[None, :]).abs() <= 1
    return exact | neighbors | protected[:, None] | protected[None, :]


def _reference(q, k, v, sinks, video_rows, tau, prefix):
    """Explicitly replace each omitted token by its block representative.

    Each omitted value appears once per original token. This provides an
    independent check of the online kernel's multiplicity and log-base math.
    The learned sink is a separate logit with an all-zero value.
    """
    n, heads, dim = q.shape
    group = torch.arange(heads) // (heads // k.shape[1])
    km, vm = _means(k), _means(v)
    exact = _routes(q, km, video_rows, tau, prefix)
    block = torch.arange(n) // 64
    keys, values = (x.float().transpose(0, 1)[group] for x in (k, v))
    pooled_k, pooled_v = (x.float()[group][:, block] for x in (km, vm))
    result = torch.empty_like(q, dtype=torch.float32)
    for i, part in enumerate(q.float().split(64)):
        use_token = exact[:, i, block, None]
        key = torch.where(use_token, keys, pooled_k)
        value = torch.where(use_token, values, pooled_v)
        logits = (part.transpose(0, 1) @ key.transpose(1, 2)) / math.sqrt(dim)
        sink = sinks[:, None, None].expand(-1, len(part), 1)
        weights = torch.cat((logits, sink), dim=-1).softmax(-1)
        result[i * 64:(i + 1) * 64] = (weights[..., :-1] @ value).transpose(0, 1)
    return result, exact.sum(-1, dtype=torch.int32)


class SolAttention(unittest.TestCase):
    def test_pool_and_population_moments(self):
        for n in (1, 63, 64, 65, 128, 9 * 64 + 7):
            with self.subTest(n=n):
                _, k, v, _ = _inputs(n)
                if n > 64 and n % 64:
                    k[-(n % 64):].add_(3.0)
                k_before, v_before = k.clone(), v.clone()
                km, vm, mu, var = sol.pool(k, v)
                expected = _means(k_before)
                torch.testing.assert_close(km, expected, atol=0, rtol=0)
                torch.testing.assert_close(vm, _means(v_before), atol=0, rtol=0)
                torch.testing.assert_close(mu, expected.float().mean(1))
                torch.testing.assert_close(var, expected.float().var(1, unbiased=False))
                torch.testing.assert_close(k, k_before, atol=0, rtol=0)
                torch.testing.assert_close(v, v_before, atol=0, rtol=0)

    def test_pool_rejects_empty_or_mismatched_tensors(self):
        _, k, v, _ = _inputs(65)
        for keys, values in ((k[:0], v[:0]), (k, v[:-1]), (k[:, 0], v[:, 0])):
            with self.assertRaises(ValueError):
                sol.pool(keys, values)

    def test_cpu_fallback_leaves_buffers_untouched(self):
        q, k, v, sinks = _inputs(513)
        counts = torch.full((4, 9), -1, dtype=torch.int32)
        for out in (q, torch.full_like(q, 17)):
            before = out.clone()
            self.assertFalse(sol.try_sol(q, k, v, sinks, 473, 1.0, out, protected_prefix=19, counts=counts))
            torch.testing.assert_close(out, before, atol=0, rtol=0)
            self.assertTrue((counts == -1).all())

    def test_reference_per_head_routing_and_partial_boundaries(self):
        q, k, v, sinks = _signed_case()
        # Blocks 0,1 and 7,8,9 are protected. A row in block 3 also keeps
        # 2,3,4. Positive scores over the mean select blocks 5 and 6.
        result, counts = _reference(q, k, v, sinks, 7 * 64 + 17, 0.0, 65)
        self.assertEqual(counts[:, 3].tolist(), [10, 8, 8, 10])
        self.assertEqual(counts[:, 5].tolist(), [8, 10, 10, 8])
        self.assertTrue((counts[:, [0, 1, 7, 8, 9]] == 10).all())
        # At half a standard deviation above the mean, only one of those
        # two extra blocks qualifies. At a full deviation neither qualifies.
        for tau, selected in ((0.5, [9, 8, 8, 9]), (1.0, [8, 8, 8, 8])):
            mask = _routes(q, _means(k), 7 * 64 + 17, tau, 65)
            self.assertEqual(mask[:, 3].sum(-1).tolist(), selected)
        dense, _ = _reference(q, k, v, sinks, len(q), 1.0, len(q))
        torch.testing.assert_close(result[:128], dense[:128])
        torch.testing.assert_close(result[7 * 64:], dense[7 * 64:])
        self.assertGreater((result - dense).abs().max().item(), 0.01)

    def test_reference_equal_threshold_and_sink(self):
        n = 8 * 64
        q, k, v, _ = _inputs(n)
        q.zero_()
        v.fill_(1)
        sinks = torch.tensor([math.log(n), 1000., -1000., math.log(n * 3)])
        actual, counts = _reference(q, k, v, sinks, n, 0.0, 0)
        # A strict comparison rejects ties. Even a full last block stays exact.
        self.assertEqual(counts[0].tolist(), [3, 4, 4, 4, 4, 4, 3, 8])
        expected = torch.tensor([0.5, 0., 1., 0.25])
        torch.testing.assert_close(actual, expected[None, :, None].expand_as(actual))

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA") == "1"
                         and not torch.version.hip and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+ with Triton")
    @torch.inference_mode()
    def test_cuda(self):
        tie = _inputs(512)
        tie[0].zero_()
        tie[2].fill_(1)
        tie[3].copy_(torch.tensor([math.log(512), 1000., -1000., math.log(1536)]))
        for data, video, tau, prefix in (
            (_signed_case(), 7 * 64 + 17, 0.0, 65),
            (_signed_case(), 7 * 64 + 17, 0.5, 65),
            (tie, 512, 0.0, 0),
            (_inputs(8 * 64 + 5, heads=64, groups=8), 7 * 64, 0.85, 17),
            (_inputs(33 * 64 + 1, heads=2, groups=1), 33 * 64, 1.3, 0),
        ):
            with self.subTest(n=len(data[0]), heads=data[0].shape[1], tau=tau):
                expected, exact = _reference(*data, video, tau, prefix)
                q, k, v, sinks = (x.cuda() for x in data)
                self.assertFalse(sol.try_sol(q, k, v, sinks, video, tau, q,
                                             protected_prefix=prefix, counts=exact))
                for reuse in (False, True):
                    out = q if reuse else torch.empty_like(q)
                    counts = None if reuse else torch.full_like(exact, -1, device=q.device)
                    self.assertTrue(sol.try_sol(q, k, v, sinks, video, tau, out,
                                                protected_prefix=prefix, counts=counts))
                    if counts is not None:
                        torch.testing.assert_close(counts.cpu(), exact, atol=0, rtol=0)
                        torch.testing.assert_close(q.cpu(), data[0], atol=0, rtol=0)
                    actual = out.float().cpu()
                    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.016)
                    self.assertLess((actual - expected).norm().item(), 0.009 * expected.norm().item())


if __name__ == "__main__":
    unittest.main()
