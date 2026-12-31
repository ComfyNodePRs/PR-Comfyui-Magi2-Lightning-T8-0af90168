import os
from unittest import TestCase, mock

import torch
from backend import t8_branch_sum as core
from backend.t8_projections import CompactSum, compact_slots


def reference(data, ids, weights, valid):
    terms = torch.zeros(data.shape, device=data.device, dtype=torch.float32)
    terms.index_copy_(0,ids[:valid],data[:valid].float()*weights[:valid,None])
    x = terms.view(-1,8,512)
    return ((x[:,0]+x[:,4])+(x[:,1]+x[:,5]))+(x[:,2]+x[:,6])+(x[:,3]+x[:,7])


class CompactOrder(TestCase):
    def exercise(self,device,rows,ratio,kind):
        generator = torch.Generator(device=device).manual_seed(6132)
        n = rows * 8
        valid = int(ratio*n)
        data = torch.randn((n,512), device=device, generator=generator, dtype=kind)
        data[valid:] = float('nan')
        ids = torch.randperm(n, device=device, generator=generator)
        weights = torch.rand(n, device=device, generator=generator)
        weights[valid:] = float('nan')
        acc = CompactSum(ids,weights,rows,512)
        for begin in range(0,valid,403):
            acc.write(begin,data[begin:min(valid,begin+403)])
        expect = reference(data,ids,weights,valid)
        got = acc.finish()
        self.assertTrue(torch.equal(got,expect))

    def test_fixed_order_and_missing_slots(self):
        for a,b in [(1,.0),(51,.13),(513,.95),(634,1.)]:
            self.exercise('cpu',a,b,torch.bfloat16)

    def aligned(self,device,rows,ratio,chunk,kind):
        seed = torch.Generator(device=device).manual_seed(7732)
        n = rows*8
        ids = torch.randperm(n,device=device,generator=seed)
        weights = torch.randn(n,device=device,generator=seed)
        data = torch.randn((n,512),device=device,dtype=kind,generator=seed)
        valid = int(ratio*n)
        data[valid:] = float("nan")
        weights[valid:] = float("nan")
        # Independent loop in ascending bank order, one run per token.
        inv = ids.argsort().view(-1,8).sort(1).values
        expected = weights.new_zeros(rows,512)
        for col in inv.unbind(1):
            terms = data.index_select(0,col).float()*weights[col,None]
            expected.add_(terms.masked_fill_((col>=valid)[:,None],0.))
        for acc in (CompactSum(ids,weights,rows,512,serial=True),core.StreamingSum(ids,weights,rows,512)):
            for a in range(0,valid,chunk):
                acc.write(a,data[a:min(a+chunk,valid)])
            self.assertTrue(torch.equal(acc.finish(),expected),type(acc))

    def test_source_order_and_low_memory_equivalence(self):
        for a,b,c in [(1,0.,8),(13,.3,1),(599,.79,333),(700,1.,2104)]:
            self.aligned("cpu",a,b,c,torch.bfloat16)
        import types
        from backend import stream,weights
        gate = types.SimpleNamespace(fmt="convrot_w4a4",rotated=True)
        opts = weights.Swap(int4_kernel="aligned")
        self.assertFalse(stream._fuse_rotation(gate,opts))
        src = torch.empty((12,16,512),dtype=torch.bfloat16)
        for family,budget in ((CompactSum,2**20),(core.StreamingSum,0)):
            with mock.patch("backend.t8_projections.MAX_COMPACT",budget):
                allocate,ordered = stream._accumulator(src,opts,8,512,gate)
                self.assertTrue(ordered)
                acc = allocate(torch.randperm(96),torch.rand(96))
                self.assertIsInstance(acc,family)
                if family is CompactSum:
                    self.assertTrue(acc.serial)
                with self.assertRaises(ValueError):
                    acc.write(1,src[0])

    def test_invalid_buffer_and_lazy_materialization(self):
        ids = torch.arange(16)
        x = torch.randn(16,512,dtype=torch.bfloat16)
        weights = torch.randn(16)
        acc = CompactSum(ids,weights,2,512)
        self.assertIsNone(acc.data)
        with self.assertRaises(ValueError):
            acc.write(1,x[:1])
        with self.assertRaises(ValueError):
            acc.write(0,x[:1].float())
        acc.write(0,x[:3])
        with self.assertRaises(ValueError):
            acc.write(3,x)
        with self.assertRaises(TypeError):
            acc.write(3,x[3:].half())
        with self.assertRaises(ValueError):
            CompactSum(ids,weights,3,512)
        for invalid in [-1,17]:
            with self.assertRaises(ValueError):
                core.reduce_sum(x,weights,ids,invalid)
        with mock.patch.dict(os.environ,{'MAGI2_T8_COMPACT_SUM':'1'}):
            self.assertFalse(compact_slots('per_clip',x,8,512))

    def test_gpu_sum(self):
        if os.getenv('T8_MAGI2_TEST_CUDA') != '1' or not torch.cuda.is_available() or core.triton is None:
            self.skipTest("Requires opt-in CUDA with Triton")
        for t in (torch.bfloat16,torch.float16):
            for a,b in [(1,.3),(612,.52),(1110,1.),(13320,.73)]:
                self.exercise('cuda',a,b,t)
                self.aligned('cuda',a,b,4111,t)
        self.assertFalse(core._failed_step)
        self.assertNotIn(torch.device('cuda',torch.cuda.current_device()),core._failed)
