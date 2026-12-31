import os
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless
import torch
from backend import magi2 as m, t8_mhc as mhc, t8_qkv as qkv
from backend.t8_int4 import profile_fusion, record_fused_op


class TestGuards(TestCase):
    def test_fallback_and_scoped_accounting(self):
        buf = torch.zeros(7, 4, 4)
        out = torch.full_like(buf, 3)
        with mock.patch.dict(os.environ, MAGI2_T8_MHC="1", MAGI2_T8_QKV="1"):
            self.assertFalse(mhc.try_normalize(m.HyperConnection,buf,out))
            self.assertFalse(qkv.supported(buf,64,8,128))
            self.assertFalse(qkv.try_merge(buf,None,0,None,None,None,buf,buf,buf,0,True))
            self.assertIsNone(qkv.try_gate(buf,buf,None,slice(0,7),True))
        self.assertTrue((out==3).all())
        a,b={},{}
        with profile_fusion(a):
            record_fused_op("first")
            with profile_fusion(b):
                record_fused_op("second")
            record_fused_op("first")
        self.assertEqual(a["first_calls"],2)
        self.assertEqual(b["second_calls"],1)
        self.assertNotIn("first_calls",b)
        self.assertNotIn("second_calls",a)

    def test_float_and_final_dtype_checks(self):
        prob=torch.full((4,4,4),.25)
        out=torch.empty_like(prob,dtype=torch.bfloat16)
        checked=set()
        def good(src,dst):
            return dst.copy_(src)
        def drift(src,dst):
            dst.copy_(src)
            if dst.dtype==torch.float32:dst.view(-1)[0]+=1.e-7
        def cast(src,dst):
            dst.copy_(src)
            if dst.dtype==torch.bfloat16:dst.view(-1)[0]=0.
        with mock.patch.object(mhc,'_checked',checked):
            for fun in (drift,cast):
                with mock.patch.object(mhc,'_launch',fun):
                    self.assertFalse(mhc._checked_write(("probe",),prob,out,lambda:prob))
                    self.assertFalse(checked)
            ref=mock.Mock(return_value=prob)
            with mock.patch.object(mhc,'_launch',good):
                self.assertTrue(mhc._checked_write(("probe",),prob,out,ref))
                self.assertTrue(mhc._checked_write(("probe",),prob,out,ref))
                self.assertTrue(mhc._checked_write(("other",),prob,out,ref))
            self.assertEqual(ref.call_count,2)

    def test_rejects_multi_kind_and_channels(self):
        norms=m.RMSNorm(128,3,out_dtype=torch.float32)
        with torch.no_grad():
            norms.weight.copy_(torch.arange(384))
        self.assertTrue(torch.equal(qkv._scale(norms,2,[0,0,18],18),norms.weight[-128:]))
        self.assertIsNone(qkv._scale(norms,0,[5,0,13],18))
        self.assertIsNone(qkv._scale(norms,1,[0,0,18],18))
        for norm in (m.RMSNorm(96,1,out_dtype=torch.float32),m.RMSNorm(128,1),
                     m.RMSNorm(128,1,eps=1.e-5,out_dtype=torch.float32)):
            self.assertIsNone(qkv._scale(norm,0,[18],18))

    def test_qkv_reference_nonzero_offset(self):
        torch.manual_seed(748)
        for identity in (True,False):
            n=11; offset=3; total=n+7
            raw=torch.randn(n,10240).bfloat16()
            perm=torch.arange(total) if identity else torch.randperm(total)
            rope=torch.randn(total,96)
            qw,kw=torch.randn(2,128)
            q,k,v=[torch.zeros(total,h,128,dtype=torch.bfloat16) for h in (64,8,8)]
            pos=perm[offset:offset+n]
            rq,rk,rv=raw.split([8192,1024,1024],dim=1)
            for r,w,z in ((rq,qw,q),(rk,kw,k)):
                z[pos]=m.apply_rope(m.rms_norm(r.reshape(n,-1,128),w,[n],1.e-6,torch.float32),rope[pos])
            v[pos]=rv.reshape(n,8,128)
            data=raw,qw,kw,rope,perm,q,k,v,offset,identity
            self.assertTrue(qkv._check_merge(*data))
            for obj in (q,k,v):
                obj[pos[2],1,2]+=100.
                self.assertFalse(qkv._check_merge(*data))
                obj[pos[2],1,2]=0.
                if obj is q or obj is k:
                    r,w=(rq,qw) if obj is q else (rk,kw)
                    obj[pos]=m.apply_rope(m.rms_norm(r.reshape(n,-1,128),w,[n],1.e-6,torch.float32),rope[pos])


@skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available() and qkv.triton is not None,
            "Explicit CUDA + Triton checks only")
class TestCUDA(TestCase):
    @torch.inference_mode()
    def test_default_and_global_opt_out(self):
        from backend import t8_checked_fusion as rules
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("MAGI2_T8_MHC",None)
            os.environ.pop("MAGI2_T8_QKV",None)
            raw=torch.empty(2,10240,device="cuda",dtype=torch.bfloat16)
            branch=m.HyperConnection(4,3,1)
            x=torch.randn(1110,4,4,device="cuda")
            out=torch.empty_like(x,dtype=torch.bfloat16)
            automatic=rules.enabled("MAGI2_T8_MHC",x.device,mhc.triton)
            self.assertEqual(qkv.supported(raw,64,8,128),automatic)
            self.assertEqual(mhc.try_normalize(branch,x,out),automatic)
            if automatic:
                self.assertTrue(torch.equal(out,branch.sinkhorn(x).to(out.dtype)))
            os.environ["MAGI2_T8_QKV"]="0"
            os.environ["MAGI2_T8_MHC"]="0"
            self.assertFalse(qkv.supported(raw,64,8,128))
            self.assertFalse(mhc.try_normalize(branch,x,out))
            self.assertFalse(qkv.supported(raw,64,16,128))

    @torch.inference_mode()
    def test_mhc(self):
        torch.manual_seed(4400)
        layer=m.HyperConnection(4,3,1)
        with mock.patch.dict(os.environ,MAGI2_T8_MHC="1"):
            for n in (1,9,150,1024,1157,16384,16383):
                for dtype in (torch.bfloat16,torch.float32):
                    x=torch.randn(n,4,4,device="cuda")*5.
                    dst=torch.empty_like(x,dtype=dtype)
                    self.assertTrue(mhc.try_normalize(layer,x,dst))
                    self.assertTrue(torch.equal(dst,layer.sinkhorn(x).to(dtype)))
                    x.mul_(.071)
                    self.assertTrue(mhc.try_normalize(layer,x,dst))
                    self.assertTrue(torch.equal(dst,layer.sinkhorn(x).to(dtype)))
            layer.SINKHORN_ITERS=17
            self.assertFalse(mhc.try_normalize(layer,x,dst))

    @torch.inference_mode()
    def test_qkv(self):
        torch.manual_seed(77304)
        dev="cuda"
        layer=SimpleNamespace(q_norm=m.RMSNorm(128,3,out_dtype=torch.float32).to(dev),
                              k_norm=m.RMSNorm(128,3,out_dtype=torch.float32).to(dev))
        for norm in (layer.q_norm,layer.k_norm):
            norm.weight.normal_()
        for mode in ("1","torch_rms"):
            with mock.patch.dict(os.environ,MAGI2_T8_QKV=mode):
                for identity in (True,False):
                    for n,off,kind in ((1,5,2),(135,3,0),(1024,222,1),(2057,0,2)):
                        total=n+off+5
                        raw=torch.randn(n,10240,device=dev).bfloat16()
                        perm=torch.arange(total,device=dev) if identity else torch.randperm(total,device=dev)
                        pos=perm[off:off+n]
                        rope=torch.randn(total,96,device=dev)
                        q,k,v=[torch.zeros(total,h,128,device=dev,dtype=torch.bfloat16)for h in (64,8,8)]
                        sizes=[0,0,0];sizes[kind]=n
                        self.assertTrue(qkv.try_merge(raw,layer,kind,sizes,rope,perm,q,k,v,off,identity))
                        qr,kr,vr=raw.split([8192,1024,1024],dim=1)
                        for z,r,norm in ((q,qr,layer.q_norm),(k,kr,layer.k_norm)):
                            self.assertTrue(torch.equal(z[pos],m.apply_rope(norm(r.reshape(n,-1,128),sizes),rope[pos])))
                            self.assertFalse(z[perm[off+n:]].count_nonzero())
                        self.assertTrue(torch.equal(v[pos],vr.reshape(n,8,128)))
                        gate=torch.randn(total,64,device=dev).sigmoid()
                        part=qkv.try_gate(q,gate,perm,slice(off,off+n),identity)
                        ref=(q[pos].float()*gate[off:off+n,:,None]).flatten(1).bfloat16()
                        self.assertTrue(torch.equal(part,ref))
