import math
import os
import unittest
import torch
from backend import t8_sage_hadamard as had
from backend import t8_sage_av as av
from backend import t8_attention as route
from backend.t8_perf import describe
from backend.weights import Swap
from backend.attention import attention_with_sinks as dense


class RotationTest(unittest.TestCase):
    def test_query_window_policy(self):
        for n,visual,aux in ((14448,6160,128),(35455,27030,265)):
            args=(n,64,8,128,visual,0,aux)
            plain,windows=av._choose_layout(*args)
            self.assertIsNotNone(plain)
            self.assertIsNone(windows)
            whole,windows=av._choose_layout(*args,rotation=True)
            self.assertIsNone(whole)
            self.assertEqual(windows[2:4],(128,4096))
            self.assertLess(windows[-1],plain[-1])
        full,windows=av._choose_layout(1110,64,8,128,1008,0,102,rotation=True)
        self.assertIsNotNone(full)
        self.assertIsNone(windows)
        full,windows=av._choose_layout(121000,64,8,128,120221,0,779,rotation=True)
        self.assertIsNone(full)
        self.assertEqual(windows[2],256)

    def test_fallback_and_protection(self):
        mode="sage_av_hadamard"
        self.assertEqual(Swap(attention=mode).attention,mode)
        q=torch.randn(21,4,64)
        k=q[:,:1].contiguous()
        s=torch.zeros(4)
        stats={}
        with route.profile_attention(stats,mode):
            for step in range(4):
                with route.diffusion_step(step):
                    y=route.attend(q.clone(),k,k,s,21,17,mode,dense,protected_prefix=17 if step==3 else 1)
                    torch.testing.assert_close(y,dense(q,k,k,s,21))
        self.assertEqual((stats["dense_calls"],stats["sage_av_protected_calls"]), (4,3))
        self.assertEqual((stats["sage_av_calls"],stats["sage_av_fallbacks"]), (0,0))
        self.assertEqual((stats[mode+"_calls"],stats[mode+"_fallbacks"]), (0,1))
        self.assertIn(mode+" 使用密集注意力保护 3 次",describe(stats))
        self.assertIn("回退，涉及 "+mode,describe(stats))
        stats.update(sage_av_hadamard_calls=1,sage_av_dense_tail_rows=8)
        self.assertIn(mode+" 1 次",describe(stats))
        self.assertIn("剩余 8 行",describe(stats))

    def test_orthogonal(self):
        for d in (64,128):
            before=torch.random.get_rng_state()
            m=had.matrix(torch.device("cpu"),d)
            self.assertTrue(torch.equal(torch.random.get_rng_state(),before))
            self.assertTrue((m.abs()==1).all())
            self.assertTrue(torch.equal(m.float()@m.float().T,torch.eye(d)*d))
            u=torch.randn(48,d)
            k=torch.randn(67,d)
            torch.testing.assert_close((u@m.float())@(k@m.float()).T/d,u@k.T,rtol=2.e-5,atol=4.e-5)
        with self.assertRaises(ValueError):had.matrix(torch.device("cpu"),80)

    def test_invalid(self):
        x=torch.zeros(12,4,64,dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            had.encode(x,x[0],torch.empty((4,128,64),dtype=torch.int8),torch.empty((4,128)))
        self.assertFalse(av.try_av(x,x,x,x[0,0,:4],x,10,1,1,rotation=True))

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available()
                         and had.triton is not None and not torch.version.hip,"needs CUDA and Triton")
    def test_pack(self):
        rng=torch.Generator(device="cuda").manual_seed(617)
        for d in (64,128):
            for n,h,g,r in [(3,4,1,128),(254,8,2,128),(513,4,2,256),(1025,64,8,1024)]:
                p=(n+127)//128*128
                a=torch.randn(n,h,d,device="cuda",generator=rng).bfloat16()
                b=torch.randn(n,g,d,device="cuda",generator=rng).bfloat16()
                center=av._centers(a,r)
                mean=b.mean(0)
                rot=had.matrix(a.device,d)
                for q in (True,False):
                    x,w=(a,h)if q else(b,g)
                    buf=torch.full((w,p+0,d),-128,dtype=torch.int8,device=x.device)
                    scale=torch.full((w,p),float("nan"),device=x.device)
                    shift=torch.full_like(scale,float("nan"))
                    extra={"center":center,"width":r,"shift":shift}if q else{}
                    had.encode(x,mean,buf,scale,**extra)
                    self.assertTrue(torch.isfinite(scale).all() and (scale>0).all())
                    self.assertFalse((buf==-128).any() or buf[:,n:].any())
                    value=x.float()-(center.repeat_interleave(r,0)[:n].float() if q else mean.float())
                    if q:
                        expected=(value*(math.log2(math.e)/math.sqrt(d))*mean.repeat_interleave(h//g,0)).sum(2)
                        torch.testing.assert_close(shift[:,:n].T,expected,atol=2.e-6,rtol=3.e-5)
                    truth=(value.half()@rot).float()/math.sqrt(d)
                    if q:truth*=math.log2(math.e)/math.sqrt(d)
                    actual=(buf[:,:n].float()*scale[:,:n,None]).transpose(0,1)
                    self.assertLess(float((actual-truth).norm()/truth.norm().clamp_min(1.e-8)),.012)

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available()
                         and had.triton is not None and not torch.version.hip,"needs CUDA and Triton")
    def test_attention(self):
        rng=torch.Generator(device="cuda").manual_seed(400)
        for n,h,g,d,video,prefix,aux in ((693,8,2,128,447,31,71),(173,4,1,64,107,0,66),
                                         (513,8,4,64,416,8,0),(2051,8,1,128,1731,24,55)):
            def draw(c):
                return torch.randn(n,c,d,device="cuda",generator=rng).bfloat16()
            q,k,v=draw(h),draw(g),draw(g)
            s=torch.linspace(-10.,14.,h,device=q.device)
            y=torch.empty_like(q)
            ref=dense(q,k,v,s,n)
            self.assertTrue(av.try_av(q,k,v,s,y,video,prefix,aux,rotation=True))
            self.assertLess(float((y.float()-ref.float()).norm()/ref.float().norm()),.02)
            for sl in (slice(0,prefix),slice(video,video+aux)):
                if q[sl].numel():
                    z=torch.empty_like(q[sl])
                    av._cross(q[sl],k,v,s,z)
                    torch.testing.assert_close(y[sl],z,rtol=0.,atol=0.)
            inside=q.clone()
            self.assertTrue(av.try_av(inside,k,v,s,inside,video,prefix,aux,rotation=True))
            self.assertTrue(torch.equal(inside,y))
            routed=q.clone()
            stats={}
            mode="sage_av_hadamard"
            with route.profile_attention(stats,mode), route.diffusion_step(2):
                z=route.attend(routed,k,v,s,n,video,mode,dense,protected_prefix=prefix,nonvideo_rows=aux)
            self.assertEqual((stats[mode+"_calls"],stats[mode+"_fallbacks"],stats["sage_av_calls"]), (1,0,0))
            self.assertEqual(routed.data_ptr(),z.data_ptr())
            self.assertTrue(torch.equal(z,y))
            if n>1024:
                layout=av._window_layout(n,h,g,d,video,prefix,aux,center=128,limit=512)
                stats={}
                av._run_windows(q,k,v,s,y,video,prefix,aux,layout,stats,rotation=True)
                self.assertGreater(stats['sage_av_visual_windows'],1)
                self.assertEqual(stats['sage_av_dense_tail_rows'],0)
                self.assertLess(float((y.float()-ref.float()).norm()/ref.float().norm()),.02)
            q.zero_()
            k.zero_()
            v.fill_(1.)
            s.fill_(math.log(n))
            self.assertTrue(av.try_av(q,k,v,s,q,video,prefix,aux,rotation=True))
            self.assertTrue(torch.equal(q,torch.full_like(q,.5)))
