import os
from unittest import TestCase,skipUnless,mock

import torch
from backend import t8_int4 as w4
from backend.grouped import prepare_groups,grouped_mm
from backend.weights import unpack


class TestBlocks(TestCase):
    def test_cutoffs(self):
        for n,bm,gate,down in ((1,32,128,128),(32,32,128,128),(33,32,128,64),(56,32,128,64),
                               (57,64,64,64),(447,64,64,64),(448,128,64,64),(1200,128,64,64)):
            counts=(0,n,n,2*n)
            original=prepare_groups(counts)
            previous=original.bm
            original.table=sentinel=object()
            a,up=w4._aligned_tiles(original,4096,512)
            b,out=w4._aligned_tiles(original,512,2048)
            self.assertIs(a,b)
            self.assertEqual((a.bm,up,out),(bm,gate,down))
            self.assertEqual((a.counts,a.rows),(counts,4*n))
            self.assertEqual(original.bm,previous)
            self.assertIs(original.table,sentinel)
            if previous!=bm:
                self.assertIsNot(a,original)
                self.assertIsNone(a.table)
            else:self.assertIs(a,original)

    def test_unknown_or_overflow(self):
        for shape in ((256,512),(512,4096),(4096,2048),(128,32)):
            group=prepare_groups((50,40))
            self.assertEqual(w4._aligned_tiles(group,*shape),(group,128))
        for counts in [(),(0,),(2**19-100,), (2**20,)]:
            group=prepare_groups(counts)
            self.assertEqual(w4._aligned_tiles(group,4096,512),(group,128))

    @skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available() and w4.triton is not None,
                'Local CUDA and Triton checks only')
    @torch.inference_mode()
    def test_actual_fast_projection(self):
        gen=torch.Generator(device='cuda').manual_seed(6246)
        for m in (8,32,33,56,57,69,447,448,919):
            g=prepare_groups((m,0,2*m-3,m+3))
            original=g.device_table('cuda')
            metrics={}
            with w4.profile_fusion(metrics):
                for n,k in ((4096,512),(512,2048)):
                    q=torch.randint(-128,128,(4,n,k//2),device='cuda',generator=gen,dtype=torch.int8)
                    x=torch.randn(g.rows,k,device='cuda',generator=gen).bfloat16()
                    s=torch.randn((4,n),device='cuda',generator=gen).exp()
                    ref=grouped_mm(x,unpack('convrot_w4a4',(q,s)),g)
                    for key in ('1','0'):
                        with mock.patch.dict(os.environ,MAGI2_T8_W4_TILES=key):
                            actual=w4.grouped_mm_int4(x,q,s,g,aligned=True)
                            self.assertTrue(torch.equal(actual.view(torch.int16),ref.view(torch.int16)))
                    self.assertIs(original,g.table)
            self.assertEqual(metrics['aligned_int4_calls'],4)
            self.assertEqual(metrics['fallback_calls'],0)
            self.assertEqual(metrics.get('expert_tiles_calls',0),2 if m>32 else 0)
