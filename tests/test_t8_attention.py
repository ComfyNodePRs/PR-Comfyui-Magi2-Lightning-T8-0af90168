from unittest import TestCase
from unittest.mock import patch

import torch

from backend import t8_attention as attn
from backend.attention import attention_with_sinks


class AttentionDispatch(TestCase):
    def test_sol_protects_start_and_reference_heavy_sequences(self):
        self.assertFalse(attn._sol_protect(6262,6160,0))
        for i in range(8):
            with attn.diffusion_step(i):
                self.assertEqual(attn._sol_protect(6262,6160,0), i < 2)
                self.assertTrue(attn._sol_protect(14448,6160,3000))
                self.assertTrue(attn._sol_protect(50000,7500,0))
                self.assertTrue(attn._sol_protect(100,200,0))
                self.assertEqual(attn._sol_protect(14448,6160,0), i < 2)
        self.assertIsNone(attn._STEP.get())

    def test_sage_grouping_lse_and_supplied_sink(self):
        torch.manual_seed(988)
        n, h, d = 73, 8, 32
        q,k,v = [torch.randn(n,x,d).bfloat16() for x in (h,4,4)]
        sinks = torch.linspace(-9., 12., h)
        inputs = q.clone()
        def fake_sage(q, k, v, **kwargs):
            self.assertEqual(kwargs["tensor_layout"], "NHD")
            self.assertTrue(kwargs["return_lse"] and kwargs["smooth_k"])
            self.assertFalse(kwargs["is_causal"])
            self.assertTrue(q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
            self.assertEqual(q.shape[2], 2)
            scores = torch.einsum("bshd,btd->bhst",q.float(),k[:,:,0].float()) * kwargs["sm_scale"]
            y = torch.einsum("bhst,btd->bshd",scores.softmax(-1),v[:,:,0].float())
            return y.bfloat16(),torch.logsumexp(scores,dim=-1)
        expected = attention_with_sinks(q,k,v,sinks,n)
        for chunk in (1,n*d*6,n*d*8):
            y = attn._sage_grouped(q,k,v,sinks,fake_sage,max_elements=chunk)
            torch.testing.assert_close(y,expected,atol=0.004,rtol=0.01)
        self.assertTrue(torch.equal(q,inputs))

    def test_cpu_and_ineligible_fallback(self):
        q = torch.randn(12,4,16)
        k,v = torch.randn(2,12,2,16)
        sinks = torch.randn(4)
        ref = attention_with_sinks(q,k,v,sinks,12)
        for mode in attn.MODES:
            stats={}
            with (attn.profile_attention(stats,mode),
                  patch.object(attn,"_sage",side_effect=AssertionError("CPU dispatch")),
                  patch.object(attn,"_attempt",side_effect=AssertionError("CPU dispatch"))):
                y=attn.attend(q.clone(),k,v,sinks,12,11,mode,attention_with_sinks)
            self.assertTrue(torch.equal(y,ref))
            self.assertEqual((stats["dense_calls"],stats["sparse_calls"],stats["sage2_calls"]),(1,0,0))
