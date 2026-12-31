"""Audio-preserving attention, including uneven clips and aliased Q output."""
import math
import os
import unittest

import torch

from backend import t8_attention as route, t8_sage_av as av
from backend.attention import attention_with_sinks as dense


class ProtectedTests(unittest.TestCase):
    def test_modality_budget(self):
        from backend.weights import Swap
        self.assertEqual(Swap(attention="sage_av").attention, "sage_av")
        for v,p,a in [(60,60,0),(0,0,10),(101,0,0),(60,0,41),(60,-1,2),(20,10,-1)]:
            self.assertIsNone(av._layout(100,4,1,64,v,p,a))
        self.assertIsNone(av._layout(500000,64,8,128,500000,0,0))
        for rows,video,prefix,aux in [(761,455,3,62),(14448,5820,0,340),(35455,29000,101,551)]:
            n,p,r,t,peak = av._layout(rows,64,8,128,video,prefix,aux)
            self.assertEqual(n,rows-prefix-aux)
            self.assertEqual(p%128,0)
            self.assertEqual(t,math.ceil(n/r))
            self.assertLessEqual(4*64*n*t,av._MAX_ADJUST)
            self.assertLessEqual(peak,av.fine._MAX_SCRATCH)

    def test_centers_no_padding_bias(self):
        for n in [3,128,257,544]:
            x=torch.arange(n*16,dtype=torch.float32).view(n,4,4)
            torch.testing.assert_close(av._centers(x,128),torch.stack([v.mean(0) for v in x.split(128)]))

    def test_dispatch_and_conservative_fallback(self):
        x=torch.randn(14,4,64)
        k=x[:,:1].contiguous()
        s=torch.linspace(-1.,1.,4)
        info={}
        with route.profile_attention(info,"sage_av"):
            for i,p in enumerate((0,1,0,12)):
                q=x.clone()
                with route.diffusion_step(i):
                    y=route.attend(q,k,k,s,14,12,"sage_av",dense,protected_prefix=p)
                torch.testing.assert_close(y,dense(x,k,k,s,14))
        self.assertEqual([info[k] for k in ("dense_calls","sage_av_protected_calls","sage_av_fallbacks",
                         "sage_av_calls","qk_int8_calls")],[4,3,1,0,0])
        self.assertFalse(av.try_av(x,k,k,s,x,12))

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available()
                         and not torch.version.hip and torch.cuda.get_device_capability()[0]>=8,
                         "Needs CUDA and Triton")
    @torch.inference_mode()
    def test_gpu_mixed_intervals(self):
        gen=torch.Generator().manual_seed(483)
        def rand(*shape):
            return torch.randn(*shape,generator=gen).cuda()
        for n,h,g,d,video,prefix,aux in [(1,4,1,64,1,0,0),(249,64,8,128,157,7,42),
                                         (914,8,2,128,713,39,None),(512,8,2,64,312,0,19),
                                         (144,4,1,128,139,0,5),(278,8,4,64,212,17,0)]:
            q=(rand(n,h,d)+.6*rand(1,h,d)).bfloat16()
            k=(rand(n,g,d)+2*rand(1,g,d)).bfloat16()
            v=rand(n,g,d).bfloat16()
            s=torch.linspace(-9.,13.,h,device=q.device)
            ref=dense(q,k,v,s,n)
            dest=q.new_zeros(n+2,h,d)
            out=dest[1:-1]
            self.assertTrue(av.try_av(q,k,v,s,out,video,prefix,aux))
            self.assertLess(float((out.float()-ref.float()).norm()/ref.float().norm()),.03)
            self.assertFalse(dest[[0,-1]].any())
            extra=n-video if aux is None else aux
            for sl in (slice(0,prefix),slice(video,video+extra)):
                if len(q[sl]):
                    keep=torch.empty_like(q[sl])
                    av._cross(q[sl],k,v,s,keep)
                    torch.testing.assert_close(out[sl],keep,rtol=0.,atol=0.)
            saved=q.clone()
            self.assertFalse(av.try_av(q,k,v,s,q,video,prefix,n+1))
            torch.testing.assert_close(saved,q,rtol=0.,atol=0.)
            stats={}
            with route.profile_attention(stats,"sage_av"), route.diffusion_step(2):
                y=route.attend(q,k,v,s,n,video,"sage_av",dense,protected_prefix=prefix,nonvideo_rows=aux)
            self.assertEqual(stats["sage_av_calls"],1)
            self.assertEqual(q.data_ptr(),y.data_ptr())
            torch.testing.assert_close(out,y,rtol=0.,atol=0.)
            q.zero_()
            k.zero_()
            v.fill_(1.)
            s.fill_(math.log(n))
            s[:2]=torch.tensor([-1000.,1000.],device=q.device)
            self.assertTrue(av.try_av(q,k,v,s,q,video,prefix,aux))
            expected=torch.full_like(q,.5)
            expected[:,0]=1.
            expected[:,1]=0.
            torch.testing.assert_close(q,expected,rtol=0.,atol=1.e-4)
