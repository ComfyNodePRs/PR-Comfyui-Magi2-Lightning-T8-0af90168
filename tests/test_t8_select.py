"""Per-shot expert assignment, unchanged reduction order and ownership."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch
from backend import t8_select as se,t8_projections as proj,t8_hybrid as mix,weights
from backend.t8_branch_sum import reduce_sum
from backend.t8_layer_cache import retained_bytes
from backend.t8_perf import _execution


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.state=torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state,self.state)
        torch.manual_seed(3355)
        self.paths=tuple(f'moe_layer_{i:02d}.safetensors'for i in range(2,38))

    def test_only_mixed_models_can_enable_the_rule(self):
        swap=weights.Swap()
        self.assertIs(swap,mix.selected_options(swap,'cpu'))
        for k in ('energy_320',42,'oracle','av_0','',None):
            with self.subTest(k=k),self.assertRaises(ValueError):
                replace(swap,int4_priority=k)
        for k in list(mix.PRIORITIES)[1:]:
            orig=replace(swap,expert_banks=self.paths,int4_priority=k)
            out=mix.selected_options(orig,'cuda:0')
            self.assertEqual((out.int4_kernel,out.projection_policy),('aligned','per_clip'))
            self.assertEqual(orig.int4_kernel,swap.int4_kernel)
            with self.assertRaises(ValueError):mix.selected_options(orig,'cpu')
            with self.assertRaises(ValueError):mix.selected_options(replace(orig,prefetch=False),'cuda')

    def test_stable_ties_and_empty_heads(self):
        votes=torch.zeros(4096,dtype=torch.long)
        votes[:380]=3
        by_head=se.select(votes,320,False)
        shared=se.select(votes,320,True)
        self.assertEqual(by_head.sum(-1).tolist(),[20,20]+[0]*14)
        self.assertTrue(shared.flatten()[:320].all())
        self.assertFalse(shared.flatten()[320:].any())
        for value in (-1,15,4096):
            with self.assertRaises(ValueError):se.select(votes,value,False)
        with self.assertRaises(ValueError):se.select(votes[:10],16,True)

    def test_independence_under_reordering(self):
        specs=[[13,5,4],[15,14,1],[10,4,0]]
        clips=[]
        for sizes in specs:
            n=sum(sizes)
            clips.append((torch.randn(n,16,512,dtype=torch.bfloat16),torch.randn(n,16,256).topk(8).indices,
                          torch.rand(n,16,8)))
        def setup(order):
            shapes=[specs[i]for i in order]
            layout=proj.Boundaries(list(map(sum,zip(*shapes))),shapes,'cpu')
            data=[]
            for field in range(3):
                out=torch.cat([clips[i][field]for i in order])
                for i,idx in zip(order,layout.clips):out[idx]=clips[i][field]
                data.append(out)
            return layout,data
        def solve(values,layout,p):
            src,ids,w=values
            return torch.stack(se.choose(src,ids.unbind(1),w.unbind(1),layout,p),1)
        for p in list(mix.PRIORITIES)[1:]:
            solo=[solve(c,s,p)for c,s in zip(clips,specs)]
            for order in ((0,1,2),(2,0,1),(1,1,0)):
                layout,data=setup(order)
                actual=solve(data,layout,p)
                for i,idx in zip(order,layout.clips):
                    with self.subTest(profile=p,order=order,clip=i):
                        self.assertTrue(torch.equal(actual[idx],solo[i]))
        with self.assertRaises(ValueError):solve(clips[0],specs[1],'energy_320')
        with self.assertRaises(ValueError):solve(clips[0],specs[0],'off')

    def test_native_and_fitq_slots_match_single_order(self):
        n=41
        raw=torch.randn(n,256).topk(8).indices
        selector=torch.rand_like(raw,dtype=torch.float32)
        values=[torch.randn(n*8,512,dtype=torch.bfloat16)for _ in range(2)]
        for skipped in (0.,.35,1.):
            mask=(torch.rand(n,8)<skipped)
            ids=raw.masked_fill(mask,256)
            w=torch.rand(n,8).masked_fill(mask,0.)
            for interval in (0.,.23,.62,1.):
                use=selector<interval
                head,hist=se.divide(ids,w,use)
                schedules=se.chunks([head],[hist.tolist()],32)
                expected=torch.where(use.view(-1,1),values[0],values[1])
                order=ids.flatten().argsort(stable=True)
                count=int((~mask).sum())
                self.assertEqual(head.total,count)
                result=reduce_sum(expected[order],w.flatten()[order],order,count,serial=True)
                for first in (0,1):
                    completed=None
                    for q in (first,1-first):
                        dst=se.Slots(head,values[0],q,prior=completed)
                        pos,tokens,_=head.selection(q)
                        ix=head.order[pos]
                        self.assertTrue(torch.equal(tokens,(ix//8).int()))
                        for _,a,b,lengths,start,stop in schedules[q]:
                            self.assertEqual(len(lengths),b-a)
                            self.assertEqual(sum(lengths),stop-start)
                            dst.write(start,values[q][ix[start:stop]])
                        completed=dst.finish()
                    with self.subTest(skip=skipped,p=interval,first=first):
                        self.assertTrue(torch.equal(completed,result))

    def test_bad_stream_and_wrong_offsets_rejected(self):
        ids=torch.zeros(1,8,dtype=torch.long)
        keep=torch.ones_like(ids,dtype=torch.bool)
        h,c=se.divide(ids,torch.ones(1,8),keep)
        with self.assertRaises(ValueError):se.chunks([h],[c.tolist()[:-1]],32)
        with self.assertRaises(ValueError):se.chunks([h],[c.tolist()],0)
        with self.assertRaises(ValueError):se.divide(ids,torch.rand(1,8),ids)
        se.chunks([h],[c.tolist()],16)
        value=torch.zeros(8,512,dtype=torch.bfloat16)
        dst=se.Slots(h,value,0)
        with self.assertRaises(ValueError):dst.write(2,value)
        with self.assertRaises(ValueError):dst.finish()
        dst.write(0,value)
        with self.assertRaises(ValueError):se.Slots(h,value,1,prior=value[:5])

    def test_native_uses_its_own_rotation_and_never_the_fitq_cache(self):
        a=NS(fmt='fitq2',shape=(4096,4096,512))
        b=NS(fmt='fitq2',shape=(4096,512,2048))
        module=NS(source_W_gate_up=a,source_W_down=b)
        returned=[NS(fmt='convrot_w4a4',parts=[torch.ones(1)])for i in range(2)]
        with patch.object(mix.NativeLayer,'experts',side_effect=returned)as read:
            mix.attach_alternative(module,{},'x','cpu',2)
            self.assertEqual(read.call_count,2)
            for call,base,tail in zip(read.call_args_list,(a,b),('W_gate_up','W_down')):
                self.assertEqual(call.args,(f'block.layers.2.mlp.moe_mlp.{tail}',base.shape,None))
        self.assertIs(module.source_W_gate_up,a)
        self.assertEqual(module._t8_native_experts,tuple(returned))
        # A raw unowned alternative cannot live in the prepared-layer cache.
        self.assertIsNone(retained_bytes(NS(modules=lambda:[module]),NS(),'cpu','',1024))
        a.fmt='bf16'
        with self.assertRaises(ValueError):mix.attach_alternative(module,{},'x','cpu',2)

    def test_reporting_distinguishes_fully_native_and_mixed_layers(self):
        result=_execution(dict(weight_format='convrot-int4+fitq-experts',int4_layers=[2],
                   int4_expert_layers_by_pass=[36,1],int4_priority='av_640',dynamic_terms=[3,1]))
        self.assertIn('av_640',str(result))
        self.assertIn('75.0%',str(result))
        self.assertNotIn('其余层用 FITQ',str(result))
