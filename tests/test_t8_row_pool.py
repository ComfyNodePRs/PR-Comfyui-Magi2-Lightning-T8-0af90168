"""Changing an expert's cache address must never change its contents."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import unittest
import random
import os
import torch
from backend.t8_hot_rows import Rows, FillQueue, choose
from backend.t8_row_pool import Pool
from backend.t8_routing import ExpertBudget

class RotatingRows(unittest.TestCase):
    def test_rotation_after_model_freeze_without_allocating(self):
        from types import SimpleNamespace
        from backend.t8_hot_rows import GATE, DOWN, attach
        pool = Pool(2, (4,8))
        rows = Rows([0,1], (0,0), "original", strides=(4,8), pool=pool)
        owner = SimpleNamespace(row_limit=2, frozen=True, row_layers={"a":rows})
        def tensor(file, stride):
            return SimpleNamespace(row_owner=owner, _file_parts=[(file,0,stride)], shape=(4096,))
        schedule = [(0,0,4,[1,1,1,1],0,4)]
        def bind(name, ranks):
            return attach(tensor(name,GATE), tensor(name,DOWN), schedule,
                          lambda: self.fail('reallocation'), priority=ranks)
        ranks = [0.,1.,2.,3.] + [0.]*4092
        self.assertIsNone(bind("new", ranks))
        self.assertIs(bind("a", None), rows)
        self.assertEqual(set(rows.table), {0,1})
        self.assertIs(bind("a", ranks), rows)
        self.assertEqual(set(rows.table), {0,1,2,3})
        for saved in rows.saved.values():
            saved.update(rows.table)
        self.assertEqual(rows.rotation.finish(rows), 2)
        self.assertEqual(set(rows.table), {2,3})
        self.assertEqual(len(pool.free), 2)

    def test_reuse_and_cancel(self):
        rng = random.Random(283)
        strides=(12288,8192)
        pool=Pool(13,strides)
        states=[Rows(list(range(k)),[0,0],i,strides=strides,pool=pool)
                for i,k in enumerate([13,10,7,13])]
        memory=sum(len(v) for p in pool.pages.values() for v in p.buffers)
        self.assertEqual(memory,pool.extra_bytes+sum(s.size for s in states))
        data=[{b:rng.randbytes(45*b) for b in strides} for s in states]
        q=FillQueue()
        with ThreadPoolExecutor(max_workers=2) as threads:
            for step in range(8):
                for layer,bank in enumerate(states):
                    take=sorted(rng.sample(range(45),bank.rotation.count))
                    original=dict(bank.table)
                    if step:bank.rotation.begin(bank,take)
                    for b in strides:
                        for first in range(0,45,9):
                            slot=(first//9)%2
                            q.fence(slot,(bank,first))
                            req=bank.plan(layer,b*first,first,9,b,None)
                            if not req:continue
                            want=data[layer][b][first*b:(first+9)*b]
                            slab=memoryview(bytearray(want))
                            for r,_ in req.hit:slab[r*b:(r+1)*b]=bytes(b)
                            req.complete(slab,defer=True)
                            self.assertEqual(slab,want)
                            q.submit(threads,slot,req,slab)
                    q.drain()
                    cancel=step in (2,5)
                    bank.rotation.finish(bank,cancel=cancel)
                    if cancel:self.assertEqual(bank.table,original)
                    elif step:self.assertEqual(sorted(bank.table),take)
                    slots=pool.free+[v for state in states for v in state.table.values()]
                    self.assertEqual(len(set(slots)),len(slots))
                    self.assertEqual(len(pool.free),pool.capacity)
                    for b in strides:
                        self.assertEqual(bank.saved[b],set(bank.table))
                        for index,pos in bank.table.items():
                            self.assertEqual(bank.view(b)[pos*b:(pos+1)*b],
                                             data[layer][b][index*b:(index+1)*b])

    def test_abort_unpaired_and_invalid_intervals(self):
        p=Pool(3,(4,8))
        r=Rows([0,1,2],(0,0),'same',strides=(4,8),pool=p)
        r.saved[4].update([0,1,2]);r.saved[8].update([0,1,2])
        r.rotation.begin(r,[1,3,4])
        with self.assertRaises(RuntimeError):r.rotation.begin(r,[0,2,3])
        r.saved[4].update([3,4]);r.saved[8].add(3)
        self.assertEqual(r.rotation.finish(r),1)
        for saved in r.saved.values():self.assertEqual(saved,{1,2,3})
        self.assertEqual(len(p.free),3)
        for a,b in [(0,17),(10,16),(-3,6),(5,5),(10000,10001)]:
            with self.assertRaises(IndexError):_ = p.pages[4][a:b]

    def test_ranking_never_changes_routing(self):
        trial=[(0,0,4,[12,3,1,0],0,16)]
        self.assertEqual(choose(trial,2,(),[.1,.2,.4,1.]),[1,2])
        self.assertEqual(choose(trial,2,(2,),[.1,.2,.4,1.]),[0,1])
        ids=torch.tensor([[0,3,2],[1,0,2]])
        w=torch.tensor([[1.,.2,.5],[1.,.2,.8]])
        with patch.dict(os.environ,{'MAGI2_T8_RING_ROWS':'0'}):
            base=ExpertBudget('routing_high',1)
        with patch.dict(os.environ,{'MAGI2_T8_RING_ROWS':'1'}):
            active=ExpertBudget('routing_high',1)
        context=object()
        for rule in (base,active):rule.bind(2,context)
        x=base.route(0,4,ids,w)
        y=active.route(0,4,ids,w)
        self.assertIsNone(base.priority())
        self.assertEqual(len(active.priority()),4)
        self.assertTrue(all(torch.equal(a,b)for a,b in zip(x,y)))
