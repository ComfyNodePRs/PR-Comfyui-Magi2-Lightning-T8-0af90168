import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch

from backend.t8_prompt_cache import PromptCache
from backend.t8_prompt_batch import Inputs


class TestCache(unittest.TestCase):
    def setUp(self):
        self.cache=PromptCache(1)
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.assets=Path(d.name)
        self.path=self.assets/'real.gguf'
        self.path.write_bytes(b'GGUF')
        (self.assets/'config.json').write_text('{}')
        self.rows=[]
        self.stats=[]
        self.model=dict(hidden_size=8)
        self.data=[Inputs(torch.tensor([[0,k,k+4]]),1) for k in (1,2,3)]
        self.args=dict(path=self.path,assets=self.assets,device='cpu',
                       config=SimpleNamespace(to_dict=lambda:dict(self.model),hidden_size=8),
                       layer=2,interrupt=lambda:None,progress=lambda *q:self.stats.append(q))

    def encode(self,items):
        self.rows.append([int(i.ids[0,1]) for i in items])
        return tuple(i.ids[0,i.start:,None].expand(-1,self.args['config'].hidden_size).bfloat16() for i in items)

    def load(self,data=None,**kwargs):
        return self.cache.resolve(data or self.data,self.encode,**{**self.args,**kwargs})

    def test_mixed_reorder(self):
        a,b,c=self.data
        one,two=self.load([a,b])
        one.zero_()
        two.zero_()
        after=self.load([b,c,a])
        self.assertEqual(self.rows,[[1,2],[3]])
        self.assertEqual(self.cache.counters(),dict(hits=2,misses=3,evictions=0,used_bytes=96))
        self.assertEqual([int(x[0,0])for x in after],[2,3,1])
        for x in after:x.zero_()
        self.assertEqual([int(x[0,0]) for x in self.load()],[1,2,3])
        self.assertEqual(self.stats,[(3,3)])

    def test_visual_positions_are_exact_inputs(self):
        p=self.data[0]
        p.mask=torch.ones_like(p.ids)
        p.positions=torch.arange(3).view(1,1,3).repeat(3,1,1)
        p.embeds=torch.zeros(1,3,8,dtype=torch.bfloat16)
        self.load([p])
        self.load([p])
        for x in (p.embeds,p.positions,p.mask,p.ids):
            x.flatten()[0]+=1
            self.load([p])
            self.load([p])
        p.start=0
        self.load([p])
        self.assertEqual(len(self.rows),6)

    def test_files_and_modes(self):
        self.load()
        self.path.write_bytes(b'GGUF2')
        self.load()
        self.load(layer=1)
        self.load(method='list')
        self.model['vocab_size']=73
        self.load()
        with patch.dict(os.environ,{'MAGI2_T8_GGUF_FUSED':'different'}):self.load()
        (self.assets/'config.json').write_text('{"changed":true}')
        self.load()
        self.assertEqual(len(self.rows),7)
        def change(missing):
            self.path.write_bytes(b'GGUF3-overwritten')
            return self.encode(missing)
        with self.assertRaisesRegex(RuntimeError,'changed'):
            self.cache.resolve(self.data,change,**{**self.args,'layer':4})
        self.load()
        self.assertEqual(len(self.rows),9)

    def test_index_and_shards(self):
        self.path.unlink()
        a,b=self.assets/'m1.safetensors',self.assets/'m2.safetensors'
        for f in (a,b):f.write_bytes(b'1')
        index=self.assets/'model.safetensors.index.json'
        index.write_text(json.dumps(dict(weight_map={'a':a.name,'b':b.name})))
        self.load(path=self.assets)
        self.load(path=self.assets)
        b.write_bytes(b'new')
        self.load(path=self.assets)
        self.assertEqual(len(self.rows),2)
        b.unlink()
        with self.assertRaises(FileNotFoundError):self.load(path=self.assets)
        index.write_text(json.dumps(dict(weight_map={'a':'../m1.safetensors'})))
        with self.assertRaises(ValueError):self.load(path=self.assets)

    def test_budget_and_off(self):
        for v in (-1,True,1.,1025):
            with self.assertRaises(ValueError):PromptCache(v)
        self.cache=PromptCache(0)
        self.load()
        self.load()
        self.assertEqual(len(self.rows),2)
        self.assertEqual(self.cache.counters()['used_bytes'],0)
        self.cache=PromptCache(1)
        self.args['config'].hidden_size=140000
        self.load()
        self.assertEqual(self.cache.counters()['evictions'],2)
        self.assertLessEqual(self.cache.counters()['used_bytes'],1024**2)
        self.args['config'].hidden_size=350000
        self.model['hidden_size']=350000
        self.load()
        self.assertEqual(self.cache.counters()['used_bytes'],560000)

    def test_rejects_partial_and_interrupted_results(self):
        for loader in (lambda x:(),lambda x:[torch.zeros(2,8)]*len(x),
                       lambda x:[torch.full((2,8),float('nan'),dtype=torch.bfloat16)]*len(x)):
            with self.assertRaises(ValueError):
                self.cache.resolve(self.data,loader,**self.args)
        count=0
        def stop():
            nonlocal count
            count+=1
            if count==5:raise InterruptedError()
        with self.assertRaises(InterruptedError):self.load(interrupt=stop)
        self.assertEqual(self.cache.counters()['used_bytes'],0)

    def test_capacity_zero_bypasses_keying(self):
        self.cache=PromptCache(0)
        self.path.unlink()
        self.assertEqual(len(self.load()),3)


if __name__=='__main__':unittest.main()
