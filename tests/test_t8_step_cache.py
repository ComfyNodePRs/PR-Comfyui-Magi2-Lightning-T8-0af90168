"""Adversarial cases for exact cross-queue velocity reuse."""
import hashlib,json,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import torch
from backend.t8_step_cache import Predictions
from backend.t8_shot_cache import ShotCache
from backend.t8_sequence import Shots
from backend.t8_shot_steps import StepPlan
from backend.weights import Swap


class StepCacheTests(unittest.TestCase):
    def setUp(self):
        self.group=SimpleNamespace(text=torch.arange(12).bfloat16(),coords=torch.arange(3),
                modality=torch.arange(5),attention_regions=[(0,7,4,0),(7,8,4,0)],spatial=False,
                device=torch.device('cpu'),clips=[SimpleNamespace(grid=(1,2,2))]*2)
        self.x=torch.arange(15*64).reshape(15,64).float()
        self.t=self.x.flip(1)
        self.net=Mock(side_effect=lambda x,b,c,d,t,v:x+t)
        self.limit=2**20

    def apply(self,stage):
        proxy=stage.bind(self.net)
        proxy.bind_sequence(self.group,2)
        return proxy(self.x,self.group.text,self.group.coords,self.group.modality,self.t,len(self.x))

    def test_different_banks_never_reuse_identical_activations(self):
        stage=Predictions(hashlib.sha256(),{},self.limit)
        self.net.int4_opening=True
        self.apply(stage)
        kept,_=stage.retain(self.limit)
        stage=Predictions(hashlib.sha256(),kept,self.limit)
        for flag in (False,True,False,True):
            self.net.int4_opening=flag
            self.apply(stage)
        self.assertEqual(stage.hits,[2,4])
        self.assertEqual(self.net.call_count,3)

    def test_whole_batch_and_ownership(self):
        stage=Predictions(hashlib.sha256(),{},self.limit)
        first=self.apply(stage)
        valid=first.clone()
        first.zero_()
        kept,n=stage.retain(self.limit)
        self.assertEqual(n,valid.nbytes)
        self.assertFalse(stage.retain(n-1)[0])
        next_round=Predictions(hashlib.sha256(),kept,self.limit)
        for _ in range(2):
            value=self.apply(next_round)
            self.assertTrue(torch.equal(value,valid))
            value.fill_(float('nan'))
        self.assertEqual(next_round.hits,[1,2])
        self.assertEqual(self.net.call_count,1)
        for t in (self.x,self.t,self.group.text,self.group.coords,self.group.modality):
            with self.subTest(dtype=t.dtype):
                t.view(-1)[0]+=1
                self.apply(next_round)
                t.view(-1)[0]-=1
        self.group.attention_regions.reverse()
        self.apply(next_round)
        self.group.attention_regions.reverse()
        self.group.spatial=True
        self.apply(next_round)
        self.assertEqual(next_round.hits,[1,2])
        self.assertEqual(self.net.call_count,8)
        self.assertEqual(next_round.count,9)
        with self.assertRaisesRegex(ValueError,'bound inputs'):
            next_round.bind(self.net)(self.x,None,None,None,self.t,15)

    def test_over_budget_and_order(self):
        limit=self.x.nbytes*2
        stage=Predictions(hashlib.sha256(),{},limit)
        for n in (1,2,3):
            self.apply(stage)
            self.t.add_(1)
        first,second=list(stage.pending.values())
        self.assertEqual(stage.staged,limit)
        keep,size=stage.retain(limit-1)
        self.assertEqual(size,limit//2)
        self.assertIs(first,next(iter(keep.values())))
        self.assertFalse(torch.equal(first,second))

    @torch.inference_mode()
    def test_model_lora_cancel_and_release(self):
        with tempfile.TemporaryDirectory()as tmp:
            directory=Path(tmp)
            weight=directory/'block.safetensors'
            weight.write_bytes(b'model')
            swap=Swap(int4_kernel='aligned',projection_policy='per_clip')
            source=Shots().append(torch.randn(1,5120)).append(torch.randn(3,5120))
            patch_layers={'block.2':[(torch.ones(1,2),torch.zeros(2,1),.6)]}
            loaded=(directory,swap,(weight,),None,patch_layers)
            cache=ShotCache()
            hits=[]
            def ask(n,fail=False,enabled=True):
                plan,shots=StepPlan.build(source,f'{n}, {n}','per_shot')
                def work(plan,items,w,h,step_cache=None):
                    if step_cache is not None:
                        self.apply(step_cache)
                        hits.append(list(step_cache.hits))
                    if fail:raise InterruptedError()
                    return [(self.x,self.t)for _ in items.items],json.dumps({'summary_zh':'完成。'})
                _,msg=cache.sample(1,loaded,plan,shots,64,64,2.,12.5,15,None,work,reuse_steps=enabled)
                note=json.loads(msg)['shot_cache']
                self.assertLessEqual(note['stored_bytes'],2**20)
                return note
            self.assertEqual(ask(8)['step_entries'],1)
            ask(16)
            patch_layers['block.2'][0][0][0,0]+=1
            with self.assertRaises(InterruptedError):ask(16,fail=True)
            ask(16)
            weight.write_bytes(b'different')
            ask(8)
            self.assertEqual(hits,[[],[1],[],[],[]])
            with patch.object(torch.backends.cuda,'math_sdp_enabled',
                              return_value=not torch.backends.cuda.math_sdp_enabled()):
                ask(8)
                self.assertEqual(hits[-1],[])
            self.assertTrue(cache._steps)
            ask(8,enabled=False)
            self.assertFalse(cache._steps)
            ask(16)
            self.assertTrue(cache._steps)
            cache.clear()
            self.assertFalse(cache._steps or cache._items)
