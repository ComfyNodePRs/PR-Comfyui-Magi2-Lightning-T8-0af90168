"""No model files required. GPU cases explicitly opt in on the tested CUDA stack."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import os
import unittest

import torch
import nodes
from backend import grouped,t8_fitq_accel as acc,t8_fitq_codec as codec,t8_fitq_gate,t8_perf,t8_int4
from backend.t8_attention import diffusion_step
from backend.weights import Swap


class PrecisionPolicy(unittest.TestCase):
    def test_defaults_and_graph(self):
        node=nodes.NODE_CLASS_MAPPINGS["T8MAGI2FITQPrecision"]()
        self.assertEqual(node.RETURN_TYPES,("MAGI2_SWAP",))
        self.assertEqual(node.INPUT_TYPES()["required"]["swap"],("MAGI2_SWAP",))
        s=Swap(ram_policy="fitq_stream",ram_cache_gb=4,attention="sage_sol_fast")
        self.assertEqual(node.settings(s),(s,))
        t,=node.settings(s,"fp8","int8","torch","middle")
        self.assertEqual(t,replace(s,fitq_dense="fp8",fitq_experts="int8",fitq_qk_rope="torch",fitq_precision_window="middle"))
        self.assertEqual(s.fitq_dense,"bf16")
        for name in ("fitq_dense","fitq_experts","fitq_qk_rope","fitq_precision_window"):
            with self.assertRaises(ValueError):replace(s,**{name:"invalid"})

    def test_context_isolation_and_interrupts(self):
        a=Swap(fitq_dense="int8",fitq_experts="fp8")
        b=Swap(fitq_experts="int8")
        self.assertEqual(acc._precision.get(),("bf16","bf16"))
        with acc.scope(a):
            self.assertEqual(acc._precision.get(),("int8","fp8"))
            with self.assertRaises(InterruptedError),acc.scope(b):
                self.assertEqual(acc._precision.get(),("bf16","int8"))
                raise InterruptedError()
            self.assertEqual(acc._precision.get(),("int8","fp8"))
        self.assertEqual(acc._precision.get(),("bf16","bf16"))

    def test_protected_steps(self):
        s=Swap(fitq_dense="fp8",fitq_experts="int8",fitq_precision_window="middle")
        with acc.scope(s):self.assertEqual(acc._precision.get(),("bf16","bf16"))
        for n in [1,2,8,10,16,25]:
            for i in range(n):
                with diffusion_step(i,n),acc.scope(s):
                    self.assertEqual(acc._precision.get(),("fp8","int8")if 0<i<n-1 else("bf16","bf16"))
        for args in ((2,None,1),(5,8,3),(6,8,2),(0,8,1)):
            with diffusion_step(*args),acc.scope(s):
                self.assertEqual(acc._precision.get(),("bf16","bf16"))

    def test_cpu_and_nonfitq(self):
        x=torch.randn((30,512),dtype=torch.bfloat16)
        w=torch.randn((512,512),dtype=torch.bfloat16)
        s=Swap(fitq_dense='int8',fitq_experts='int8')
        with torch.inference_mode(),acc.scope(s),patch.object(torch.cuda,'get_device_capability',side_effect=AssertionError):
            for fmt in ('fitq2','int8_tensorwise','convrot_w4a4',None):
                self.assertIs(acc.weight(NS(fmt=fmt),w),w)
            self.assertIsNone(acc.expert_mode(x,s,NS(fmt='fitq2'),NS(fmt='fitq2')))
            for dst in [None,torch.empty((30,512),dtype=x.dtype)]:
                z=acc.linear(x,w,dst)
                self.assertTrue(torch.equal(z,x@w.T))
                if dst is not None:self.assertIs(z,dst)

    def test_explicit_policy(self):
        dev=torch.device('cuda:0')
        with torch.inference_mode(),patch.object(acc,"_validated_device",return_value=False),acc.scope(Swap(fitq_dense="int8")):
            self.assertIsNone(acc._mode("DENSE",dev))
        s=Swap(fitq_experts="fp8")
        head=torch.empty((1,512),dtype=torch.bfloat16)
        with acc.scope(s),patch.object(acc,"_mode",return_value="fp8"):
            a=NS(fmt='fitq2',code='fq1p25')
            b=NS(fmt='fitq2',code='fq2')
            self.assertEqual(acc.expert_mode(head,s,a,a),"fp8")
            self.assertIsNone(acc.expert_mode(head,s,a,b))
            self.assertIsNone(acc.expert_mode(head,s,b,a))
            self.assertIsNone(acc.expert_mode(head,replace(s,fast_grouped_mm=False),a,a))
            self.assertIsNone(acc.expert_mode(head,replace(s,int4_kernel='unpack'),a,a))

    def test_capability_matrix(self):
        for arch in [(8,0),(8,6),(8,9),(9,0),(12,0)]:
            self.assertTrue(acc.available(arch,'EXPERT','int8'))
            self.assertEqual(acc.available(arch,'EXPERT','fp8'),arch in ((8,9),(12,0)))
        for arch in [(7,5),(9,1),(12,9)]:
            self.assertFalse(acc.available(arch,'DENSE','int8'))
            self.assertFalse(acc.available(arch,'EXPERT','fp8'))

    def test_faults_are_not_masked(self):
        for err in (torch.cuda.OutOfMemoryError('oom'),RuntimeError('cuda error'),KeyboardInterrupt()):
            with self.assertRaises(type(err)):
                acc._disable('EXPERT',torch.device('cuda:0'),'int8',err)

    def test_metrics(self):
        s=dict(weight_format="magi2-fitq2-v1",fitq_bpw="2.25",fitq_dense_requested="fp8",fitq_experts_requested="fp8",fitq_dense_fp8_calls=348)
        msg=" ".join(t8_perf._execution(s))
        self.assertIn('348',msg)
        self.assertIn('FP8',msg)
        self.assertIn('2.25',msg)
        self.assertNotIn('INT8',msg)


def ready():
    return os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available() and acc._validated_device(torch.device('cuda:0'))


@unittest.skipUnless(ready(),"requires opt-in and the validated SM120 build")
class PrecisionCUDA(unittest.TestCase):
    def setUp(self):
        self.dev=torch.device("cuda:0")
        self.gen=torch.Generator(device=self.dev).manual_seed(8714)

    @torch.inference_mode()
    def test_probe_preserves_rng(self):
        before=torch.cuda.get_rng_state(self.dev)
        for part in ('DENSE','EXPERT'):
            for mode in ('int8','fp8'):
                if acc.available(torch.cuda.get_device_capability(self.dev),part,mode):
                    self.assertTrue(acc._probe(self.dev,part,mode))
        self.assertTrue(torch.equal(before,torch.cuda.get_rng_state(self.dev)))

    @torch.inference_mode()
    def test_dense_storage_roundtrip_and_fallback(self):
        w=torch.randn((1024,512),device=self.dev,dtype=torch.bfloat16,generator=self.gen)
        x=torch.randn((1024,512),device=self.dev,dtype=w.dtype,generator=self.gen)
        x[0]=0.
        ref=x@w.T
        for mode,bound in [('int8',.02),('fp8',.05)]:
            if not acc.available(torch.cuda.get_device_capability(self.dev),'DENSE',mode):continue
            with acc.scope(Swap(fitq_dense=mode)):
                state=acc.weight(NS(fmt='fitq2'),w)
                self.assertIsInstance(state,tuple)
                for out in [None,torch.empty_like(ref)]:
                    result=acc.linear(x,state,out)
                    self.assertEqual(result.dtype,ref.dtype)
                    if out is not None:self.assertIs(result,out)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertEqual(result[0].count_nonzero().item(),0)
                    self.assertLess(float((result.float()-ref.float()).norm()/ref.float().norm()),bound)
                for count in [5,31,127,129]:
                    self.assertTrue(torch.equal(acc.linear(x[:count],state),x[:count]@w.T))

    def bank(self,code,n,k):
        words=codec.CODES[code].words
        u=torch.randint(-2147483648,2147483647,(3,n//16,k//16*words),device=self.dev,dtype=torch.int32,generator=self.gen)
        s=torch.rand((3,n),device=self.dev,generator=self.gen)*.1+.01
        sg=torch.randint(-2147483648,2147483647,(1,k//32),device=self.dev,dtype=torch.int32,generator=self.gen).expand(3,-1)
        return NS(fmt="fitq2",code=code,unit=.128,block=1024),[u,s,sg]

    @torch.inference_mode()
    def test_exact_expert_levels(self):
        for code in codec.BANK_CODES:
            bank,parts=self.bank(code,512,512)
            ref=codec.unpack(*parts[:2],code,bank.unit)
            for integer in (True,False):
                if not integer and code in codec.BANK_225:
                    with self.assertRaises(ValueError):acc.expand_bank(bank,parts,integer)
                    continue
                raw,s,factor=acc.expand_bank(bank,parts,integer)
                restored=raw.float().mul_(factor).mul_(s[...,None]).bfloat16()
                self.assertTrue(torch.equal(ref,restored),code)
                self.assertEqual(s.data_ptr(),parts[1].data_ptr())

    @torch.inference_mode()
    def test_fused_expert_matches_unfused_int8(self):
        gate,gs=self.bank("fq1",4096,512)
        down,ds=self.bank("fq1p5",512,2048)
        for block in (512,1024):
            down.block=block
            for counts in [(13,0,32),(128,7,900),(810,0,1021)]:
                g=grouped.prepare_groups(counts)
                head=torch.randn((256,512),device=self.dev,dtype=torch.bfloat16,generator=self.gen)
                take=torch.randint(0,len(head),(sum(counts),),device=self.dev,dtype=torch.int32,generator=self.gen)
                pair=acc.expert(head.index_select(0,take),gate,gs,g,True)
                h=t8_fitq_gate.apply(pair,ds[2][0],block)
                y=acc.expert(h,down,ds,g,True)
                stats={}
                with t8_int4.profile_fusion(stats):
                    z=acc.accelerated_pair(head,take,gate,down,gs,ds,g)
                self.assertTrue(torch.equal(z,y))
                self.assertEqual(stats['fitq_pair_int8_calls'],1)
                self.assertEqual(stats['fitq_expert_int8_calls'],2)
