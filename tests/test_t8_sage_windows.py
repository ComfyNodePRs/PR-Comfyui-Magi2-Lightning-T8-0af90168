"""Long-query scheduling, safe in-place completion and real optional Triton."""
import os
import math
import unittest
from unittest.mock import patch

import torch

from backend import t8_sage_av as av
from backend.attention import attention_with_sinks as dense


class TestSageWindows(unittest.TestCase):
    def test_limits_and_regions(self):
        for rows in (128,145,14448,35455,80000,121000,195000,260000):
            for prefix,aux,refs in ((0,0,0),(4,0,48),(0,13,65),(1,4,0)):
                video=rows-refs-aux
                plan=av._window_layout(rows,64,8,128,video,prefix,aux)
                self.assertIsNotNone(plan)
                n,p,r,span,peak=plan
                self.assertEqual(n,rows-prefix-aux)
                self.assertEqual((p%128,span%128),(0,0))
                self.assertLessEqual(peak,av.fine._MAX_SCRATCH)
                self.assertLessEqual(4*n*64*math.ceil(span/r),av._MAX_ADJUST)
                used=covered=0
                for i,j,active in av._windows(rows,video,prefix,aux,span):
                    self.assertEqual(i,covered)
                    self.assertLess(i,j)
                    self.assertLessEqual(j-i,span)
                    for a in (i,j-1):
                        self.assertEqual(active,prefix<=a<video or video+aux<=a<rows)
                    if active:used+=j-i
                    covered=j
                self.assertEqual((used,covered),(n,rows))
        self.assertIsNone(av._layout(121000,64,8,128,112800,0,320))
        for shape in ((1,0,1,64),(999,7,2,128),(17,4,1,8),(280000,64,8,128)):
            self.assertIsNone(av._window_layout(*shape,shape[0],0,0))
        for kw in (dict(limit=0),dict(center=192),dict(limit=127)):
            self.assertIsNone(av._window_layout(193,4,1,128,101,7,22,**kw))
        with patch.object(av,'_MAX_ADJUST',64):
            self.assertIsNone(av._window_layout(193,4,1,128,101,7,22))

    def _mock_windows(self,fail,stop=False):
        # The mock backend contaminates the temporary destination before
        # throwing. A retry must read the original rows exactly once.
        original=torch.arange(390,dtype=torch.float32)[:,None,None].expand(-1,4,64).clone()
        q=original.clone()
        stats={}
        k=torch.zeros_like(q[:,:1])
        s=torch.zeros(4)
        calls=0
        def compute(x,kk,vv,ss,b,*args):
            nonlocal calls
            calls+=1
            b.fill_(12345.)
            if calls==fail:raise torch.cuda.OutOfMemoryError("injected after writing tmp")
            b.copy_(x+1.)
        def cross(x,kk,vv,ss,dst):
            if stop:raise RuntimeError("unrecoverable simulated error")
            dst.copy_(x+10.)
        plan=av._window_layout(len(q),4,1,64,307,0,13,limit=128)
        with patch.object(av,'_keys',return_value=None),patch.object(
                av,'_visual_window',side_effect=compute),patch.object(av,'_cross',side_effect=cross):
            av._run_windows(q,k,k,s,q,307,0,13,plan,stats)
        return original,q,stats

    def test_no_repeated_query_after_allocation_failure(self):
        x,y,m=self._mock_windows(2)
        self.assertTrue(torch.equal(y[:128],x[:128]+1.))
        self.assertTrue(torch.equal(y[128:],x[128:]+10.))
        self.assertEqual(m,dict(sage_av_window_calls=1,sage_av_visual_windows=1,sage_av_dense_tail_rows=262))
        with self.assertRaises(av._IncompleteWindows):self._mock_windows(2,True)
        with self.assertRaises(torch.cuda.OutOfMemoryError):self._mock_windows(1)

    def test_visual_and_raw_regions(self):
        x,y,m=self._mock_windows(-1)
        actual=y-x
        self.assertTrue(torch.all(actual[307:320]==10.))
        self.assertTrue(torch.all(actual[:307]==1.))
        self.assertTrue(torch.all(actual[320:]==1.))
        self.assertEqual(m["sage_av_visual_windows"],4)
        self.assertEqual(m["sage_av_dense_tail_rows"],0)

    @unittest.skipUnless(os.environ.get("T8_MAGI2_TEST_CUDA")=='1' and
                         torch.cuda.is_available() and not torch.version.hip and
                         torch.cuda.get_device_capability()[0]>=8,"needs CUDA and Triton")
    @torch.inference_mode()
    def test_gpu_complete_windows(self):
        gen=torch.Generator().manual_seed(381)
        def rand(n,h,d):
            return torch.randn(n,h,d,generator=gen).cuda().bfloat16()
        for n,h,g,d,video,prefix,aux in [(1,4,1,64,1,0,0),(881,8,2,128,549,7,49),
                        (1259,64,8,128,899,87,98),(520,8,2,128,340,0,0),
                        (616,16,4,64,600,73,16),(519,8,2,64,519,0,0)]:
            q,k,v=rand(n,h,d),rand(n,g,d),rand(n,g,d)
            k+=rand(1,g,d)*1.75
            s=torch.linspace(-6.,12.,h,device=q.device)
            ref=dense(q,k,v,s,n)
            truth=q.new_empty(q.shape)
            layout=av._window_layout(n,h,g,d,video,prefix,aux,limit=256)
            av._run_windows(q,k,v,s,truth,video,prefix,aux,layout)
            x=q.clone()
            stats={}
            with patch.object(av,'_layout',return_value=None),patch.object(
                    av,'_window_layout',return_value=layout):
                self.assertTrue(av.try_av(x,k,v,s,x,video,prefix,aux,stats=stats))
            self.assertTrue(torch.equal(truth,x))
            self.assertEqual(stats["sage_av_dense_tail_rows"],0)
            self.assertTrue(torch.isfinite(x).all())
            rel=(x.float()-ref.float()).norm()/ref.float().norm()
            self.assertLess(float(rel),.022)
            for lo,hi in ((0,prefix),(video,video+aux)):
                if lo==hi:continue
                tmp=torch.empty_like(q[lo:hi])
                av._cross(q[lo:hi],k,v,s,tmp)
                self.assertTrue(torch.equal(x[lo:hi],tmp))
            if n==881:
                actual=av._visual_window
                counter=[]
                def interrupt(*args):
                    counter.append(1)
                    if len(counter)==2:raise torch.cuda.OutOfMemoryError('synthetic')
                    actual(*args)
                v2=q.clone()
                m={}
                with patch.object(av,'_visual_window',side_effect=interrupt):
                    av._run_windows(v2,k,v,s,v2,video,prefix,aux,layout,m)
                stop=prefix+256
                self.assertEqual(m["sage_av_dense_tail_rows"],n-stop)
                self.assertTrue(torch.equal(x[:stop],v2[:stop]))
                tmp=torch.empty_like(q[stop:])
                av._cross(q[stop:],k,v,s,tmp)
                self.assertTrue(torch.equal(v2[stop:],tmp))

if __name__=='__main__':unittest.main()
