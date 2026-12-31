"""Test the optional per-sample transfer without requiring pinned memory."""
import os,unittest
from unittest.mock import patch
import torch
from backend import t8_lora_transfer as tr, t8_lora_runtime as rt

def factors():
    g=torch.Generator().manual_seed(1041)
    return tuple((torch.randn((3,r,256)if modal else (r,256),generator=g).bfloat16(),
                  torch.randn((3,48,r)if modal else (144,r),generator=g).bfloat16(),s)
                 for r,s,modal in ((2,.1,False),(5,-.7,True),(4,.375,False)))

class Transfers(unittest.TestCase):
    def test_slabs_are_immutable_copies_with_distinct_views(self):
        entries=factors()
        data=tr.Slab(entries,sum(a.nbytes+b.nbytes for a,b,s in entries),pinned=False)
        result=data.unpack('cpu')
        for (a,b,s),(c,d,t) in zip(entries,result,strict=True):
            self.assertTrue(torch.equal(a,c) and torch.equal(b,d))
            self.assertEqual(s,t)
            for ar in (c,d):
                self.assertEqual(ar.untyped_storage().data_ptr(),data.data.data_ptr())
        entries[0][0].zero_()
        self.assertNotEqual(int(result[0][0].count_nonzero()),0)

    def test_optional_and_bounded(self):
        for raw,n in (('-5',0),('0',0),('16.5',0),('48',48),('99999',1024)):
            with patch.dict(os.environ,{'MAGI2_T8_LORA_PIN_MB':raw}):
                self.assertEqual(tr.capacity(),n*1024**2)
        entries=factors()
        with patch.dict(os.environ,{'MAGI2_T8_LORA_PIN_MB':'1'}):
            p=tr.Transfer(None)
        self.assertIs(p.prepare(entries,torch.device('cpu')),entries)
        device=torch.device('cuda')
        with patch('backend.weights._host_headroom',return_value=0):
            self.assertIs(p.prepare(entries,device),entries)
        with patch('backend.weights._host_headroom',return_value=2**30),\
             patch.object(tr,'Slab',side_effect=RuntimeError('pin unavailable')):
            self.assertIs(p.prepare(entries,device),entries)
            self.assertEqual(p.remaining,0)

    def test_exact_multi_adapter_order_and_statistics(self):
        key='custom'
        entries=factors()
        x=torch.randn((13,256)).bfloat16()
        init=torch.randn(13,48).bfloat16()
        def compute():
            stats={}
            with rt.use_loras({key:entries},stats):
                dst=init.clone()
                for _ in range(2):
                    delta=rt.projection_lora(key,True,x)
                    for k in range(3):delta(x,dst,k)
            return dst,stats
        with patch.dict(os.environ,{'MAGI2_T8_LORA_PIN_MB':'0'}):reference,_=compute()
        prepare=tr.Transfer.prepare
        constructor=tr.Slab
        class Local(constructor):
            def __init__(self,items,nbytes):super().__init__(items,nbytes,pinned=False)
        with patch.dict(os.environ,{'MAGI2_T8_LORA_PIN_MB':'2'}),\
             patch.object(tr.Transfer,'prepare',lambda p,e,d:prepare(p,e,torch.device('cuda'))),\
             patch.object(tr,'Slab',Local),patch('backend.weights._host_headroom',return_value=2**30):
            actual,stats=compute()
        self.assertTrue(torch.equal(actual,reference))
        self.assertEqual(stats['lora_projections'],18)
        self.assertEqual(stats['lora_combined_transfers'],2)
        self.assertEqual(stats['lora_saved_transfers'],10)
        self.assertEqual(stats['lora_pinned_bytes'],sum(a.nbytes+b.nbytes for a,b,_ in entries))
        self.assertIsNone(rt.projection_lora(key,True,x))

if __name__=='__main__':unittest.main()
