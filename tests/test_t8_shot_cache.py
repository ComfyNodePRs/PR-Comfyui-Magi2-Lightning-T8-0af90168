"""Per-shot memoization must preserve ordering, conditioning and ownership."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from backend.references import ReferenceLatents
from backend.t8_shot_cache import ShotCache
from backend.t8_sequence import Shots
from backend.t8_shot_steps import StepPlan
from backend.weights import Swap


class ShotCacheTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.file=self.root/'block.safetensors'
        self.file.write_bytes(b'original')
        self.swap=Swap(int4_kernel='aligned',projection_policy='per_clip')
        self.loras={}
        self.inputs=[torch.full((1,5120),i,dtype=torch.bfloat16)for i in (1,2,3)]
        self.refs=ReferenceLatents(images=[torch.ones(48,1,2,2),torch.zeros(48,1,2,2)],
            audios=[torch.ones(2,64)],videos=[torch.zeros(48,2,2,2),torch.ones(48,2,2,2)],audio_parents=[0])
        self.shots=Shots(tuple((x,self.refs if i==1 else None)for i,x in enumerate(self.inputs)))
        self.cache=ShotCache()
        self.calls=[]
        self.large=False

    def request(self,expected,steps='8,16,25',seed=100,layout='per_shot',sizes='',selected='',
                seconds=2.,fps=12.5,frame=None,shots=None,cap=8,render=None,profiles=""):
        plan,inputs=StepPlan.build(shots or self.shots,steps,layout)
        plan=plan.profiles(profiles,layout)
        plan,w,h=plan.spatial(sizes,64,64)
        plan,inputs,w,h=plan.select(inputs,selected,w,h)
        def sample(sub,items,w,h):
            sub.validate(items,max(sub.steps),len(items.items))
            self.calls.append((sub,items,w,h))
            return [(torch.full((160000 if self.large else 7,),float(i+n)),torch.full((3,),float(s)),
                    fps,self.root/'stats')for i,n,s in zip(sub.sources,sub.steps,sub.seeds(seed))],json.dumps(
                    dict(summary_zh="完成。",full_passes=max(sub.steps)))
        model=(self.root,self.swap,(self.file,),None,self.loras)
        before=len(self.calls)
        values,text=self.cache.sample(cap,model,plan,inputs,w,h,seconds,fps,seed,frame,render or sample)
        record=json.loads(text)
        details=record['shot_cache']
        self.assertEqual(details['rendered'],expected)
        self.assertEqual(len(self.calls)-before,int(bool(expected)))
        self.assertLessEqual(details['stored_bytes'],cap*2**20)
        self.assertEqual(details['seeds'],plan.seeds(seed))
        self.assertEqual([int(r[0][0])for r in values],[n+i for n,i in zip(plan.steps,plan.sources)])
        self.assertEqual(len(values),len(plan.sources))
        self.assertEqual(details['requested'],list(plan.selected or range(1,len(plan.steps)+1)))
        self.assertEqual(len(details['reused'])+len(expected),len(values))
        self.assertEqual(record['full_passes'],max(self.calls[-1][0].steps)if expected else 0)
        return values

    @torch.inference_mode()
    def test_seed_only_job_edit_uses_matching_shot_results(self):
        a = self.shots.with_seeds("997, -, 23815")
        b = self.shots.with_seeds("997, -, 23816")
        self.request([1,2,3],shots=a)
        self.request([2],shots=a,seed=900)
        self.assertEqual(self.calls[-1][0].seeds(900), [901])
        self.request([3],shots=b,seed=900,selected="3,1")
        self.assertEqual(self.calls[-1][0].seeds(900), [23816])
        self.request([],shots=b,seed=900)

    @torch.inference_mode()
    def test_keep_only_matching_clock_profiles(self):
        self.request([1,2,3])
        modes="full, time_fidelity, time_quality"
        self.request([2,3],profiles=modes)
        self.assertEqual(self.calls[-1][0].modes,("time_fidelity","time_quality"))
        self.request([],profiles=modes,selected="3,1")
        self.request([1],profiles="time_fast, time_fidelity, time_quality",selected="3,1")
        self.request([],profiles="full")

    @torch.inference_mode()
    def test_copy_prompt_and_shape(self):
        a=self.request([1,2,3])
        a[0][0].fill_(0)
        b=self.request([])
        b[1][0].zero_()
        c=self.request([])
        self.assertNotEqual(c[1][1].data_ptr(),b[1][1].data_ptr())
        self.inputs[0][0,0]=9.
        self.request([1])
        self.request([2],steps='8,17,25')
        self.request([2],sizes='-,128x64,-')
        self.assertEqual(self.calls[-1][2:],(128,64))
        self.request([],sizes='-,128x64,-',selected="2 1")
        self.request([],selected='3,1,2')
        self.cache.clear()
        self.request([1,2,3])

    def test_composed_selection(self):
        opts=dict(layout='compare',sizes='64x80, -,128x64')
        self.request([8,4,1],selected='8,4,1',**opts)
        self.request([7,2,6],selected='7,4,8,2,6,1',**opts)
        sub,items,_,_=self.calls[-1]
        self.assertEqual(sub.selected,(7,2,6))
        self.assertEqual(sub.sources,(2,0,1))
        self.assertEqual(sub.steps,(8,16,25))
        self.assertEqual(sub.sizes,((128,64),(64,80),(64,64)))
        self.request([3,5,9],**opts)
        self.request([],**opts)
        self.inputs[1].zero_()
        self.request([6,5,4],selected='1,9,6,5,4,8',**opts)
        self.assertEqual(self.calls[-1][0].sources,(1,1,1))
        self.assertEqual(self.calls[-1][0].selected,(6,5,4))

    def test_audio_image_and_video(self):
        self.request([1,2,3])
        self.refs.images.reverse()
        self.request([2])
        self.refs.videos[0].add_(2.)
        self.request([2])
        self.refs.audios[0].mul_(2.)
        self.request([2])
        self.refs.audio_parents[0]=1
        self.request([2])
        self.refs=replace(self.refs,audio_normalized=False)
        items=list(self.shots.items)
        items[1]=(self.inputs[1],self.refs)
        self.request([2],shots=Shots(tuple(items)))

    def test_global_inputs(self):
        all_rows=[1,2,3]
        self.request(all_rows)
        self.request(all_rows,fps=25.)
        self.request(all_rows,seconds=3.)
        self.request(all_rows,seed=101)
        self.request(all_rows,frame=torch.ones(48,1,4,4))
        self.request(all_rows,frame=torch.zeros(48,1,4,4))
        self.request(all_rows,steps='9,18,25',seed=104)
        self.file.write_bytes(b'new')
        self.request(all_rows)
        self.loras['a']=[(torch.ones(1,4),torch.ones(4,1),.6)]
        self.request(all_rows)
        self.request([])
        a,b,_=self.loras['a'][0]
        self.loras['a'][0]=(a,b,.3)
        self.request(all_rows)
        a.zero_()
        self.request(all_rows)
        (self.root/'audio_latent_stats.safetensors').write_bytes(b'changed')
        self.request(all_rows)
        self.swap=replace(self.swap,expert_banks=tuple(
            self.root/f'moe_layer_{i:02d}.safetensors'for i in range(2,38)))
        self.request(all_rows)
        self.swap.expert_banks[-1].write_bytes(b'changed')
        self.request(all_rows)
        with patch.dict('os.environ',MAGI2_T8_LAYOUT='other'):
            self.request(all_rows)

    def test_reject_and_no_publication(self):
        for opts in [dict(attention='sage_av'),dict(int4_kernel='auto'),dict(projection_policy='packed'),
                     dict(expert_policy='routing_high')]:
            with patch.object(self,'swap',replace(self.swap,**opts)),self.assertRaises(ValueError):
                self.request([])
        for cap in (0,-1,513,True,1.5):
            with self.assertRaises(ValueError):self.request([],cap=cap)
        self.request([1,2,3])
        self.inputs[1].mul_(4)
        def failed(*a):raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError,'interrupted'):self.request([],render=failed)
        self.request([2])
        def changed(*a):
            self.file.write_bytes(b'shard was replaced')
            return [()], '{}'
        self.inputs[1].mul_(2)
        with self.assertRaisesRegex(RuntimeError,'文件发生变化'):self.request([],render=changed)
        self.request([1,2,3])

    def test_memory_bound(self):
        self.large=True
        self.request([1,2,3],cap=1)
        self.request([1,2],cap=1)
        self.request([1,2],cap=3)
        self.request([],cap=3)
        self.request([1,2,3],cap=1)
        self.request([],selected='3',cap=1)


if __name__=='__main__':unittest.main()
