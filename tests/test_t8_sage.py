"""CPU checks for SageAttention's MAGI-2 sink normalization and dispatch guards."""
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from backend import t8_sage as sage


class SageTests(unittest.TestCase):
    def test_tokenwise_bounds_and_guard(self):
        from backend.t8_sage_rows import _padded,try_rows
        from backend.weights import Swap
        self.assertEqual(Swap(attention="sage_fine").attention,"sage_fine")
        for args in [(0,4,1,64),(2,5,2,64),(500000,64,8,128),(5,8,2,256),(1,8,0,128)]:
            self.assertEqual(_padded(*args),0)
        self.assertEqual(_padded(129,64,8,128),256)
        q = torch.randn(5,4,128,dtype=torch.bfloat16)
        k = q[:,:1].contiguous()
        saved=q.clone()
        self.assertFalse(try_rows(q,k,k,torch.zeros(4),q))
        torch.testing.assert_close(q,saved)

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and not torch.version.hip and torch.cuda.get_device_capability()[0] >= 8,
                         "Needs CUDA and Triton")
    @torch.inference_mode()
    def test_gpu_tokenwise_shifted_uneven_and_outliers(self):
        from backend.t8_sage_rows import try_rows
        from backend.attention import attention_with_sinks
        for n,h,g,d in [(1,4,1,64),(191,64,8,128),(128,4,2,128),(274,8,4,64)]:
            q=self.rand(n,h,d).bfloat16().cuda()
            k=(self.rand(n,g,d)+2*self.rand(1,g,d)).bfloat16().cuda()
            v=self.rand(n,g,d).bfloat16().cuda()
            sinks=torch.linspace(-6.,9.,h,device=q.device)
            ref=attention_with_sinks(q,k,v,sinks,n)
            out=torch.empty_like(q)
            self.assertTrue(try_rows(q,k,v,sinks,out))
            self.assertLess(float((out.float()-ref.float()).norm()/ref.float().norm()),.035)
            self.assertTrue(try_rows(q,k,v,sinks,q))
            torch.testing.assert_close(out,q,rtol=0.,atol=0.)
            q.zero_()
            k.zero_()
            v.fill_(1.)
            sinks.fill_(math.log(n))
            sinks[:2]=torch.tensor([-1000.,1000.],device=q.device)
            self.assertTrue(try_rows(q,k,v,sinks,q))
            want=torch.full_like(q,.5)
            want[:,0]=1.
            want[:,1]=0.
            torch.testing.assert_close(q,want,rtol=0.,atol=1.e-4)

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and not torch.version.hip and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+")
    @torch.inference_mode()
    def test_gpu_shift_tail_and_sink(self):
        from backend.attention import attention_with_sinks
        for n,h,g,d in ((213,64,8,128),(128,4,1,64),(1,4,2,128)):
            q=self.rand(n,h,d).bfloat16().cuda()
            k=(self.rand(n,g,d)+self.rand(1,g,d)*2).bfloat16().cuda()
            v=self.rand(n,g,d).bfloat16().cuda()
            sinks=torch.linspace(-6.,10.,h,device=q.device)
            ref=attention_with_sinks(q,k,v,sinks,n)
            out=torch.empty_like(q)
            self.assertTrue(sage.try_sage(q,k,v,sinks,out))
            self.assertLess((out.float()-ref.float()).norm().item(),.045*ref.float().norm().item())
            self.assertTrue(sage.try_sage(q,k,v,sinks,q))
            torch.testing.assert_close(out,q,rtol=0.,atol=0.)
            q.zero_()
            k.zero_()
            v.fill_(1.)
            sinks.fill_(math.log(n))
            sinks[:2]=torch.tensor([-1000.,1000.],device=q.device)
            self.assertTrue(sage.try_sage(q,k,v,sinks,q))
            expected=torch.full_like(q,.5)
            expected[:,0]=1.
            expected[:,1]=0.
            torch.testing.assert_close(q,expected,rtol=0.,atol=.0001)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(54)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.rng)

    def test_centered_base2_lse_matches_explicit_zero_value_sink(self):
        for n, h, g, d in ((13, 64, 8, 128), (17, 8, 1, 64), (1, 4, 4, 128)):
            with self.subTest(n=n, heads=h, groups=g, dim=d):
                q = self.rand(n, h, d)
                k = self.rand(n, g, d) + 2 * self.rand(g, d)
                v = self.rand(n, g, d)
                sinks = torch.linspace(-9, 11, h)
                mean = k.mean(0, keepdim=True)

                def expand(t):
                    return t.repeat_interleave(h // g, 1).transpose(0, 1)

                logits = q.transpose(0, 1) @ expand(k).transpose(1, 2) / math.sqrt(d)
                weights = torch.softmax(torch.cat(
                    (logits, sinks[:, None, None].expand(h, n, 1)), -1
                ), -1)
                target = (weights[..., :-1] @ expand(v)).transpose(0, 1)
                centered = q.transpose(0, 1) @ expand(k - mean).transpose(1, 2) / math.sqrt(d)
                values = (torch.softmax(centered, -1) @ expand(v)).transpose(0, 1)
                lse2 = torch.logsumexp(centered, -1)[None] / math.log(2)
                dst = torch.empty_like(q)
                sage._gate(q, mean[None], values, lse2, sinks, dst)
                torch.testing.assert_close(dst, target, atol=4e-6, rtol=1e-5)
                sage._gate(q, mean[None], values, lse2, sinks, q)
                self.assertTrue(torch.equal(dst, q))

    def test_zero_centered_keys_and_half_output(self):
        for dtype in (torch.bfloat16, torch.float16):
            q = self.rand(5, 4, 128).to(dtype)
            mu = torch.zeros(1, 1, 2, 128, dtype=dtype)
            lse = torch.full((1, 4, 5), math.log2(5))
            sage._gate(q, mu, torch.ones_like(q), lse, torch.full((4,), math.log(5)), q)
            self.assertTrue(torch.equal(q, torch.full_like(q, .5)))

    def test_cpu_rejection_preserves_queries_without_touching_cuda(self):
        q = self.rand(8, 8, 128).bfloat16()
        k = self.rand(8, 2, 128).bfloat16()
        before = q.clone()
        with patch("torch.cuda.get_device_capability") as probe:
            self.assertFalse(sage.try_sage(q, k, k, self.rand(8), q))
            probe.assert_not_called()
        self.assertTrue(torch.equal(q, before))

    def test_out_of_memory_allows_dispatcher_fallback(self):
        fake = SimpleNamespace(is_cuda=True, device="cuda")
        with (patch.object(torch.version, "hip", None),
              patch("torch.cuda.get_device_capability", return_value=(12, 0)),
              patch.object(sage, "_compatible", return_value=True),
              patch.object(sage, "_run", side_effect=torch.OutOfMemoryError()) as run):
            self.assertFalse(sage.try_sage(fake, None, None, None, fake))
            run.assert_called_once()

    def test_layout_dtype_and_partial_alias_guards(self):
        storage = self.rand(10, 8, 128).half()
        q, k, sinks = storage[:9], self.rand(9, 2, 128).half(), self.rand(8)
        self.assertTrue(sage._compatible(q, k, k, sinks, q))
        self.assertTrue(sage._compatible(q, k, k, sinks, torch.empty_like(q)))
        self.assertFalse(sage._compatible(q, k, k, sinks, storage[1:]))
        self.assertFalse(sage._compatible(q, q, q, sinks, q))
        self.assertFalse(sage._compatible(q, k, k, sinks[:-1], q))
        self.assertFalse(sage._compatible(q, k, k.float(), sinks, q))
        self.assertFalse(sage._compatible(q, k, k[:-1], sinks, q))
        self.assertFalse(sage._compatible(q, k, k, sinks.to("meta"), q))
        noncontig = self.rand(9, 8, 256).half()[..., ::2]
        self.assertFalse(sage._compatible(noncontig, k, k, sinks, q))

    def test_memory_and_index_limits_without_large_allocations(self):
        self.assertTrue(sage._fits(6251, 64, 8, 128))
        for shape in ((0, 64, 8, 128), (31, 64, 0, 128), (31, 13, 4, 128),
                      (31, 64, 8, 127), (1, 65536, 8, 128), (180000, 64, 8, 128)):
            self.assertFalse(sage._fits(*shape))
        self.assertTrue(sage._fits(90000, 64, 8, 128))
        with patch.object(sage, "_MAX_SCRATCH", 2**48):
            self.assertTrue(sage._fits(262143, 64, 8, 128))
            self.assertFalse(sage._fits(262144, 64, 8, 128))


if __name__ == "__main__":
    unittest.main()
