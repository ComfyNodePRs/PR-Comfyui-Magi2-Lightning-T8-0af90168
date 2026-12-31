"""Isolation of per-clip dense and router matrix shapes."""
import unittest
from types import SimpleNamespace
import torch
from backend import stream
from backend.magi2 import ForwardContext
from backend.t8_projections import Boundaries, blocks, intervals, router, BranchSum, ordered_slots
from backend.weights import Swap


class ClipRows(unittest.TestCase):
    def setUp(self):
        self.clips = [SimpleNamespace(modality=torch.tensor(values)) for values in
                      [[0,0,0,1,2,2,0,1,2], [0,0,0,1,2], [0,0,0,1,0,0]]]
        self.modal = torch.cat([s.modality for s in self.clips]*2)
        self.ctx = ForwardContext(self.modal,len(self.modal))
        self.layout = Boundaries.build(self.ctx,self.clips,2)
        self.x = torch.arange(len(self.modal)*4,dtype=torch.float32).reshape(-1,4)

    def test_clip_local_order(self):
        start = 0
        for clip,indices in zip(self.clips*2,self.layout.clips):
            ref = torch.argsort(clip.modality,stable=True)+start
            torch.testing.assert_close(self.ctx.perm[indices],ref)
            start += len(clip.modality)
        self.assertEqual(start,len(self.x))
        self.assertEqual(self.ctx.sizes,self.layout)

    def test_chunk_boundaries_even_without_text(self):
        sizes = self.layout
        rows = list(stream.chunks(sizes,4))
        previous = 0
        clip_labels = torch.repeat_interleave(torch.arange(6),torch.tensor([9,5,6]*2))[self.ctx.perm]
        for sl,kind,counts in rows:
            self.assertEqual(sl.start,previous)
            previous = sl.stop
            self.assertEqual(counts[kind],sl.stop-sl.start)
            self.assertLessEqual(sum(counts),4)
            self.assertTrue(torch.all(self.modal[self.ctx.perm[sl]]==kind))
            self.assertEqual(clip_labels[sl].unique().numel(),1)
        self.assertEqual(previous,len(self.x))
        self.assertEqual(len(list(intervals(sizes,2,64))),4)
        self.assertEqual(len(list(intervals(self.ctx.sizes,2,64))),1)

    def test_scatter_back(self):
        w = torch.randn(7,4)
        for clips in [None,self.layout.clips]:
            out = torch.full((len(self.x),7),float('nan'))
            for x,y in blocks(self.x,out,3,clips):
                self.assertLessEqual(len(x),3)
                torch.mm(x,w.T,out=y)
            torch.testing.assert_close(out,self.x@w.T,atol=1e-4,rtol=1e-5)
            scores = router(self.x.to(torch.bfloat16),w,clips)
            torch.testing.assert_close(scores,self.x@w.T,atol=1e-4,rtol=1e-5)

    def test_repeated(self):
        clip = self.clips[0]
        ctx = ForwardContext(clip.modality,len(clip.modality))
        self.assertIs(Boundaries.build(ctx,[clip],1),ctx.sizes)
        ctx = ForwardContext(clip.modality.repeat(3),len(clip.modality)*3)
        layout = Boundaries.build(ctx,[clip],3)
        self.assertEqual(layout.counts,((4,2,3),)*3)

    def test_projector_materializes_once(self):
        w = torch.randn(11,4)
        hits = []
        def materialize(i,j,device):
            hits.append((i,j))
            return w[i:j]
        matrix = SimpleNamespace(materialize=materialize,rotated=False)
        base = SimpleNamespace(out_features=11,num_modality=1)
        op = stream.Projector(base,matrix)
        y = op(self.x,4,clips=self.layout.clips)
        torch.testing.assert_close(y,self.x@w.T,atol=1e-4,rtol=1e-5)
        self.assertEqual(hits,[(0,11)])

    def test_bad_layout(self):
        for values in [[(1,1,0)],[(1,2,0),(0,0,0)],[(1,-1,0),(0,3,0)],[(1,2)]]:
            with self.assertRaises(ValueError):
                Boundaries([1,2,0],values,'cpu')
        self.assertEqual(Swap().projection_policy,'packed')
        with self.assertRaises(ValueError):
            Swap(projection_policy='bad')

    def test_sum_skipped_and_permuted_slots(self):
        rows,k,width = 51,8,64
        ids = torch.randperm(rows*k)
        values = torch.randn(rows*k,width)
        end = rows*k-39
        ref = torch.zeros_like(values)
        ref[ids[:end]] = values[:end]
        for chunk in (1,17,1024):
            acc = BranchSum(ids,rows,width)
            for i in range(0,end,chunk):
                acc.write(i,values[i:min(i+chunk,end)])
            torch.testing.assert_close(acc.finish(),ref.view(rows,k,width).sum(1),rtol=0.,atol=0.)
        self.assertTrue(ordered_slots("per_clip",1110,8,512))
        self.assertFalse(ordered_slots("packed",1110,8,512))
        self.assertFalse(ordered_slots("per_clip",20000,8,512))
        with self.assertRaises(ValueError):
            BranchSum(ids[:-1],rows,width)
