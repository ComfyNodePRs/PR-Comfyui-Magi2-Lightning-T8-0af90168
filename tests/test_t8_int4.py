"""ConvRot expert parity with a signed-nibble reference implementation."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from backend import grouped, t8_int4


def _inputs(device, counts, n, k):
    gen = torch.Generator(device=device).manual_seed(113)
    x = torch.randn((sum(counts), k), device=device, dtype=torch.bfloat16, generator=gen)
    codes = torch.randint(-8, 8, (len(counts), n, k), dtype=torch.int8, device=device, generator=gen)
    packed = (codes[..., 0::2] & 15) | (codes[..., 1::2] << 4)
    scale = torch.rand((len(counts), n), device=device, generator=gen) / (4 * k**0.5)
    return x, codes, packed, scale


def _reference(x, codes, scale, counts, after):
    weights = codes.float() if after else (codes.float() * scale[..., None]).bfloat16().float()
    rows = []
    for inp, weight, s in zip(x.split(counts), weights, scale):
        out = F.linear(inp.float(), weight)
        rows.append(out * s if after else out)
    return torch.cat(rows)


class Int4Experts(unittest.TestCase):
    def test_dual8_limits_and_exact_portable_fallback(self):
        from backend.weights import Swap
        from backend import t8_dual8
        self.assertEqual(Swap(int4_kernel="dual8").int4_kernel,"dual8")
        for block in (32,64):
            for n,k in ((4096,512),(512,2048)):
                self.assertTrue(t8_dual8.supported(512,k,n,block))
                self.assertFalse(t8_dual8.supported(2**19,k,n,block))
                self.assertFalse(t8_dual8.supported(0,k,n,block))
        self.assertFalse(t8_dual8.supported(1,512,4096,16))
        self.assertFalse(t8_dual8.supported(1,1024,4096,64))
        counts=[7,0,2]
        x,_,q,s=_inputs("cpu",counts,128,64)
        stats={}
        with t8_int4.profile_fusion(stats):
            y=t8_int4.grouped_mm_int4(x,q,s,counts,dual8=True)
        self.assertTrue(torch.equal(y,t8_int4.grouped_mm_int4(x,q,s,counts)))
        self.assertEqual(stats['dual8_fallbacks'],1)
        self.assertEqual(stats['dual8_calls'],0)
        self.assertEqual(stats['w4a8_fallbacks'],0)
        for key in ('int8_inputs','scale_after_dot'):
            with self.assertRaises(ValueError):
                t8_int4.grouped_mm_int4(x,q,s,counts,dual8=True,**{key:True})

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA") == "1" and t8_int4.triton is not None
                         and torch.cuda.is_available() and not torch.version.hip
                         and torch.cuda.get_device_capability()[0] >= 8, "Needs CUDA and Triton")
    @torch.inference_mode()
    def test_dual8_signed_residual_and_ragged_gpu_tiles(self):
        for counts in ([9,0,2],[66,3,129,0]):
            for n,k in ((4096,512),(512,2048)):
                x,w,q,s=_inputs('cuda',counts,n,k)
                x[0].zero_()
                x[1:4,0]=torch.tensor([127.,-127.,63.5],device=x.device)
                stats={}
                with t8_int4.profile_fusion(stats):
                    y=t8_int4.grouped_mm_int4(x,q,s,counts,dual8=True)
                self.assertEqual(stats['dual8_calls'],1)
                self.assertEqual(stats['dual8_fallbacks'],0)
                self.assertEqual(stats['w4a8_calls'],0)
                amp=torch.exp2(torch.ceil(torch.log2(x.float().abs().amax(-1,keepdim=True).clamp_min(1.e-18)/127.)))
                z=x.float()/amp
                hi=(z+.5).floor()
                lo=((z-hi)*256.+.5).floor().clamp(-128,127)
                expected=[]
                for a,b,c,r,t in zip(hi.split(counts),lo.split(counts),w,amp.split(counts),s):
                    h=F.linear(a,c.float()).int()
                    l=F.linear(b,c.float()).int()
                    expected.append((h*256+l).float()*(r/256.*t[None,:]))
                self.assertTrue(torch.equal(y,torch.cat(expected).bfloat16()))

    def test_w4a8_cpu_portable_is_exact(self):
        from backend.weights import Swap
        from backend import t8_w4a8
        self.assertEqual(Swap(int4_kernel="w4a8").int4_kernel,"w4a8")
        rows = [5,0,1,2]
        x,_,q,s = _inputs("cpu",rows,128,64)
        stats = {}
        with t8_int4.profile_fusion(stats):
            result = t8_int4.grouped_mm_int4(x,q,s,rows,int8_inputs=True)
        expected = t8_int4.grouped_mm_int4(x,q,s,rows)
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
        self.assertEqual(stats["w4a8_calls"],0)
        self.assertEqual(stats["w4a8_fallbacks"],1)
        self.assertIsNone(t8_w4a8.try_project(x,q,s,grouped.prepare_groups(rows)))

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA") == "1" and t8_int4.triton is not None
                         and torch.cuda.is_available() and not torch.version.hip
                         and torch.cuda.get_device_capability()[0] >= 8, "Needs CUDA and Triton")
    @torch.inference_mode()
    def test_w4a8_gpu_signed_tiles_and_zero_rows(self):
        for rows in ([2,0,17,1],[71,0,1,129]):
            for n,k in ((4096,512),(512,2048)):
                x,codes,q,s = _inputs("cuda",rows,n,k)
                x[0].zero_()
                stats = {}
                with t8_int4.profile_fusion(stats):
                    y = t8_int4.grouped_mm_int4(x,q,s,rows,int8_inputs=True)
                self.assertEqual(stats["w4a8_calls"],1)
                self.assertEqual(stats["w4a8_fallbacks"],0)
                scale = (x.float().abs().amax(-1,keepdim=True)*(1./127.)).clamp_min(1.e-20)
                a = x.float()/scale
                act = (a+torch.where(a>=0,.5,-.5)).to(torch.int8)
                # FP32 represents all the possible integer products and sums here.
                expected = torch.cat([F.linear(v.float(),w.float())*(r*b[None,:])
                    for v,w,r,b in zip(act.split(rows),codes,scale.split(rows),s)])
                self.assertEqual(y[0].abs().max().item(),0.)
                rel = lambda z: float((z.float()-y.float()).norm()/z.float().norm())
                self.assertLess(rel(expected.bfloat16()),.001)
                self.assertLess(rel(_reference(x,codes,s,rows,False)),.017)

    def test_all_byte_values(self):
        q = torch.arange(-128, 128, dtype=torch.int8).view(1, 256, 1)
        pairs = [[(i + 8) % 16 - 8, i // 16] for i in range(-128, 128)]
        expected = torch.tensor(pairs, dtype=torch.float32).T
        actual = t8_int4.grouped_mm_int4(torch.eye(2), q, torch.ones((1, 256)), [2])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cpu_strides_empty_experts_and_scale_shapes(self):
        counts = [1, 0, 7, 3, 0]
        x, codes, packed, scale = _inputs("cpu", counts, 9, 26)
        expected = _reference(x, codes, scale, counts, False).bfloat16()
        groups = grouped.prepare_groups(counts)
        for fast in (True, False):
            for scales in (scale, scale[..., None]):
                actual = t8_int4.grouped_mm_int4(
                    x.T.contiguous().T, packed.transpose(1, 2).contiguous().transpose(1, 2),
                    scales, groups, fast=fast)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIsNone(groups.table)
        self.assertFalse(t8_int4.can_use_int4_grouped_mm(x.device, (packed, scale)))
        empty = t8_int4.grouped_mm_int4(x[:0], packed, scale, [0] * len(counts))
        self.assertEqual(empty.shape, (0, 9))

    def test_reject_invalid_shapes_and_types(self):
        counts = [1, 2]
        x, _, q, s = _inputs("cpu", counts, 128, 64)
        for key in ("scale_after_dot","int8_inputs","dual8"):
            with self.assertRaises(ValueError):
                t8_int4.grouped_mm_int4(x,q,s,counts,aligned=True,**{key:True})
        for args in [(x, q, s, [3]), (x, q, s, [2, 2]), (x, q, s, [-1, 4]),
                     (x, q, s[..., :1], counts), (x[:, 1:], q, s, counts),
                     (x, q.to(torch.uint8), s, counts), (x, q, s.half(), counts)]:
            with self.assertRaises(ValueError):
                t8_int4.grouped_mm_int4(*args)

    def test_failure_reverts_to_original_rounding(self):
        counts = [1, 0, 5]
        x, codes, q, s = _inputs("cpu", counts, 128, 64)
        with patch.object(t8_int4, "_failed_devices", set()), \
                patch.object(t8_int4, "can_use_int4_grouped_mm", return_value=True), \
                patch.object(t8_int4, "_launch", side_effect=RuntimeError("compiler unavailable")), \
                self.assertLogs(t8_int4.log, level="WARNING"):
            actual = t8_int4.grouped_mm_int4(x, q, s, counts)
            self.assertIn(x.device, t8_int4._failed_devices)
        expected = _reference(x, codes, s, counts, False).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_sample_local_fusion_report(self):
        a, b = {}, {}
        x, _, q, s = _inputs("cpu", [2], 128, 64)
        with t8_int4.profile_fusion(a):
            t8_int4.grouped_mm_int4(x, q, s, [2])
            with t8_int4.profile_fusion(b):
                pass
        self.assertEqual(a["fallback_calls"], 1)
        self.assertEqual(a["fused_int4_calls"], 0)
        self.assertEqual(b["fallback_calls"], 0)

    def test_oom_is_not_swallowed(self):
        counts = [2]
        x, _, q, s = _inputs("cpu", counts, 128, 64)
        with patch.object(t8_int4, "can_use_int4_grouped_mm", return_value=True), \
                patch.object(t8_int4, "_launch", side_effect=torch.cuda.OutOfMemoryError()), \
                self.assertRaises(torch.cuda.OutOfMemoryError):
            t8_int4.grouped_mm_int4(x, q, s, counts)

    def test_routed_batch_matches_original_across_subchunks(self):
        from backend import stream
        from backend.weights import Swap

        counts = [1, 0, 5, 1]
        x, _, gate, gs = _inputs("cpu", counts, 512, 256)
        _, _, down, ds = _inputs("cpu", counts, 256, 256)
        matrix = SimpleNamespace(fmt="convrot_w4a4", rotated=True)
        tokens = torch.tensor([0, 1, 4, 0, 2, 3, 5, 6, 0])
        weights = torch.linspace(0, 1, len(tokens))

        def run(mode):
            acc = torch.zeros_like(x, dtype=torch.float32)
            stream._run_expert_batch(x, tokens, weights, 1, 8, counts, (gate, gs), (down, ds),
                                     matrix, matrix, Swap(int4_kernel=mode), 3, acc)
            return acc

        expected = run("unpack")
        # Exercise the dispatcher for both projections, but run the portable
        # implementation of each projection. No CUDA device is needed.
        with patch.object(stream, "can_use_int4_grouped_mm", return_value=True), \
                patch.object(stream, "grouped_mm_int4", wraps=t8_int4.grouped_mm_int4) as project:
            for mode in ("auto", "fused", "approx", "w4a8", "dual8", "aligned"):
                project.reset_mock()
                torch.testing.assert_close(run(mode), expected, atol=0, rtol=0)
                self.assertGreaterEqual(project.call_count, 4)
                self.assertTrue(all(call.kwargs.get("aligned",False)==(mode=="aligned")
                                    for call in project.call_args_list))
                self.assertTrue(all(call.kwargs.get("int8_inputs",False)==(mode=="w4a8")
                                    for call in project.call_args_list))
                self.assertTrue(all(call.kwargs.get("dual8",False)==(mode=="dual8")
                                    for call in project.call_args_list))
                self.assertTrue(all(call.kwargs.get("scale_after_dot", False) == (mode == "approx")
                                    for call in project.call_args_list))

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA") == "1"
                         and t8_int4.triton is not None and torch.cuda.is_available()
                         and not torch.version.hip and torch.cuda.get_device_capability()[0] >= 8,
                         "Opt in with T8_MAGI2_TEST_CUDA=1 on NVIDIA SM80+ with Triton")
    @torch.inference_mode()
    def test_cuda_both_projections_and_ragged_tiles(self):
        for counts in ([1, 0, 7, 33, 0], [99, 0, 1, 253, 2]):
            groups = grouped.prepare_groups(counts)
            for n, k in ((4096, 512), (512, 2048)):
                x, codes, q, s = _inputs("cuda", counts, n, k)
                self.assertTrue(t8_int4.can_use_int4_grouped_mm(x.device, (q, s)))
                if hasattr(t8_int4.tl,"gather"):
                    from backend.weights import unpack
                    stats={}
                    with t8_int4.profile_fusion(stats):
                        aligned=t8_int4.grouped_mm_int4(x,q,s,groups,aligned=True)
                    baseline=grouped.grouped_mm(x,unpack("convrot_w4a4",(q,s)),groups)
                    self.assertEqual(stats["aligned_int4_calls"],1)
                    self.assertEqual(stats["fallback_calls"],0)
                    self.assertTrue(torch.equal(aligned,baseline))
                for after in (False, True):
                    actual = t8_int4.grouped_mm_int4(x, q, s, groups, scale_after_dot=after)
                    self.assertNotIn(x.device, t8_int4._failed_devices)
                    self.assertIsNotNone(groups.table)
                    expected = _reference(x, codes, s, counts, after)
                    relative = (actual.float() - expected).norm() / expected.norm()
                    self.assertLess(float(relative), 0.003)
                    torch.testing.assert_close(actual.float(), expected, rtol=0.005, atol=0.001)


if __name__ == "__main__":
    unittest.main()
