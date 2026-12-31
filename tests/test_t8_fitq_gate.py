import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from backend import t8_fitq_gate as gate, t8_int4, grouped
from backend.t8_fitq_codec import rotate

def enabled():
    return (os.getenv("T8_MAGI2_TEST_CUDA")=="1"
            and torch.cuda.is_available() and grouped.triton is not None
            and not torch.version.hip and torch.cuda.get_device_capability()[0]>=8)

class FitqGate(unittest.TestCase):
    def test_geometry(self):
        x=torch.zeros(3,4096,dtype=torch.bfloat16)
        s=torch.ones(64,dtype=torch.int32)
        self.assertTrue(gate.compatible(x,s,1024))
        for pair,sign,r in [(x[:0],s,512),(x,s,128),(x,s[:63],1024),(x.float(),s,1024),
                            (x,s.view(1,-1),512),(x,s.long(),512),(x[:,:2048],s,512),
                            (x.unsqueeze(0),s,512),(x.float().T.contiguous().T.bfloat16(),s,512),
                            (x.detach().requires_grad_(),s,512)]:
            self.assertFalse(gate.compatible(pair,sign,r))
        with patch.object(torch.cuda,"get_device_capability",side_effect=AssertionError):
            self.assertFalse(gate.enabled(x.device,SimpleNamespace(fast_grouped_mm=True,int4_kernel='aligned')))
            self.assertIsNone(gate.apply(x,s,1024))

    def test_switches(self):
        device=torch.device('cuda',0)
        args=SimpleNamespace(fast_grouped_mm=True,int4_kernel='aligned')
        with patch.object(gate,'triton',object()),patch.object(gate,'can_use_triton_swiglu',return_value=True), \
                patch.object(torch.version,'hip',None),patch.dict(os.environ,{gate.KEY:'1'}):
            self.assertTrue(gate.enabled(device,args))
            args.fast_grouped_mm=False
            self.assertFalse(gate.enabled(device,args))
            args.fast_grouped_mm=True
            args.int4_kernel='unpack'
            self.assertFalse(gate.enabled(device,args))
            args.int4_kernel='aligned'
            os.environ[gate.KEY]='0'
            self.assertFalse(gate.enabled(device,args))

    @unittest.skipUnless(enabled(),"requires CUDA test opt-in")
    @torch.inference_mode()
    def test_bitwise(self):
        rng=torch.Generator(device="cuda").manual_seed(8355)
        s=torch.randint(-2**31,2**31-1,(65,),device='cuda',generator=rng,dtype=torch.int32)
        counts={}
        with patch.object(gate,'_verified',set()),patch.object(gate,'_failed',set()),t8_int4.profile_fusion(counts):
            for r in (512,1024):
                for rows in (1,7,63,511,1024,2489):
                    x=(torch.randn(rows,4096,device='cuda',generator=rng)*5).bfloat16()
                    x[:,:9]=torch.tensor([-1e5,-7.,-6.99,-.5,-.0,0.,1.,7.,100.],device='cuda')
                    signs=s[1:] if rows%2 else s[:-1]
                    ref=rotate(grouped.swiglu7(x),signs,r)
                    y=gate.apply(x,signs,r)
                    self.assertIsNotNone(y)
                    self.assertTrue(torch.equal(y.view(torch.int16),ref.view(torch.int16)))
            self.assertEqual(len(gate._verified),4)
        self.assertEqual(counts["fitq_gate_fused_calls"],12)
        self.assertNotIn("fitq_gate_fallbacks",counts)

    @unittest.skipUnless(enabled(),"requires CUDA test opt-in")
    @torch.inference_mode()
    def test_mismatch_and_cuda_fault(self):
        x=torch.ones(3,4096,device='cuda',dtype=torch.bfloat16)
        signs=torch.zeros(64,device='cuda',dtype=torch.int32)
        with patch.object(gate,'_verified',set()),patch.object(gate,'_failed',set()):
            with patch.object(gate,'_launch',side_effect=RuntimeError("CUDA error")):
                with self.assertRaisesRegex(RuntimeError,'CUDA error'):
                    gate.apply(x,signs,1024)
            with patch.object(gate,'_launch',side_effect=torch.cuda.OutOfMemoryError):
                with self.assertRaises(torch.cuda.OutOfMemoryError):
                    gate.apply(x,signs,1024)
            with patch.object(gate,'_launch',return_value=x[:,:2048].clone())as bad:
                with self.assertLogs("backend.t8_fitq_gate",level="WARNING"):
                    self.assertIsNone(gate.apply(x,signs,1024))
                self.assertIsNone(gate.apply(x,signs,1024))
                self.assertEqual(bad.call_count,1)
                self.assertEqual(len(gate._failed),1)
