"""Small deterministic FITQ regression vectors. No model download needed."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import stream, t8_checkpoint as ckpt, t8_fitq as fitq, t8_fitq_codec as c, weights
from backend import t8_fitq_mm as mm, grouped, t8_int4

# Six tiles, generated using independent ComfyUI-FITQ reference spec.py
# 361d629e3e83148ea494eec1ae80ab7febfbc4f0.
VECTORS = {
    "fq1":"7997f354f1795af09b83435335e9a12a",
    "fq1p25":"8352d7a05554ea48b3c0ad380351ef80",
    "fq1p5":"0afafdaee5fbf91c7c409c3cae00cd02",
    "fq4":"c2679eb9fcfd0988229c55dd8032eb74",
    "fq4p5":"25381d61483938c4cd034910b8d5d55c",
    "fq2":"38c1f6d21afa7f563435dc997c84b20a",
    "fq2p5":"ed9b5102a89c518c35f3fe55b72aa4e3",
    "fq5":"a9a14bd9d8964b45430b6db72988c281",
    "fq5p5":"c5e5f57d54a957f71d92ac29b0f9282e",
    "fq6":"040f028d20059c37fc86b3d7f93a07ef",
}


def fixture(name):
    return np.random.default_rng(1281).integers(0,1<<32,(6,c.CODES[name].words),dtype=np.uint32)


def quant(**kwargs):
    return torch.tensor(list(json.dumps(dict(format="fitq2",version="2.0",rot_in=512,
                  rot_out=1,unit=0.03125,code="fq5",**kwargs)).encode()),dtype=torch.uint8)


class TestFusedProjection(unittest.TestCase):
    def test_early_borrow(self):
        from backend import t8_ahead as ahead
        from backend.t8_hot_rows import FillQueue
        widths = (655360,262144)
        st=SimpleNamespace(st_dev=1,st_ino=2,st_size=3,st_mtime_ns=4)
        offsets=tuple(tuple(4096+h*width*256 for h in range(16)) for width in widths)
        rows=fitq.HeadRows([255],offsets,(1,2,3,4),strides=widths)
        owner=SimpleNamespace(frozen=True,rotate_rows=False,fitq_row_bytes=sum(widths),
                              row_layers={"shard":rows})
        def bank(w):
            specs=tuple(x for offset in rows.offsets[w]for x in (("shard",offset,w,False),None))
            return SimpleNamespace(fmt="fitq2",shape=(4096,1),row_owner=owner,
                    _source_stat=st,_file_parts=specs)
        gate,down=map(bank,widths)
        staging=SimpleNamespace(pending_fills=FillQueue())
        def eligible():
            return ahead.frozen_rows(gate,down,16472,"windows_nvme",staging)
        with patch.dict(os.environ,MAGI2_T8_EARLY_HOT="1",MAGI2_T8_GATHER="1",MAGI2_T8_PACK_DIR=""):
            self.assertIsNone(eligible())
            for saved in rows.saved.values():
                saved.add(255)
            self.assertIs(eligible(),rows)
            original=down._file_parts
            down._file_parts=(*original[:-2],("shard",111,widths[1],False),None)
            self.assertIsNone(eligible())
            down._file_parts=original
            owner.rotate_rows=True
            self.assertIsNone(eligible())

    def test_signs_survive_lookahead(self):
        signs=torch.arange(16*4,dtype=torch.int32).view(16,4)
        parts=[item for h in range(16)for item in (torch.arange(256)+256*h,torch.ones(256))]
        src=SimpleNamespace(shape=(4096,1,1),parts=parts,signs=signs)
        spans=[(254,256),(256,272),(2999,3003)]
        with fitq.PrefetchReader(src,src,"cpu",False) as reader:
            def transfer(span):
                a,b=span
                return ([torch.arange(a,b)],[torch.arange(a,b)+1])
            with patch.object(reader,"_transfer",side_effect=transfer):
                for (gate,down),(a,b) in zip(reader.batches(spans),spans,strict=True):
                    self.assertTrue(torch.equal(gate[0],torch.arange(a,b)))
                    self.assertTrue(torch.equal(down[1],signs[a//256].expand(b-a,-1)))
            with ThreadPoolExecutor(1) as pool,patch.object(weights.BankReader,"_stage",
                    side_effect=lambda span:(transfer(span),span)) as stage:
                reader.pool=pool
                reader._fds["shard"]=None
                self.assertTrue(reader.prime(256,540000))
                reader._fds.clear()
                self.assertEqual(list(reader._early),[0,256])
                for span in spans[:2]:
                    (gate,down),event=reader._submit(span).result()
                    a,b=span
                    self.assertEqual(event,(a//256*256,(a//256+1)*256))
                    self.assertTrue(torch.equal(gate[0],torch.arange(a,b)))
                    self.assertTrue(torch.equal(down[0],torch.arange(a,b)+1))
                self.assertEqual(stage.call_count,2)

    def test_verified_midrange(self):
        dev=torch.device("cuda",0)
        opt=SimpleNamespace(fast_grouped_mm=True,int4_kernel="aligned")
        with patch.object(mm,"triton",object()),patch.object(mm,"_failed",set()), \
                patch.object(torch.version,"hip",None),patch.dict(os.environ,{"MAGI2_T8_FITQ_GEMM":"auto"}), \
                patch.object(torch.cuda,"get_device_capability",return_value=(12,0)) as sm, \
                patch.object(mm.t8_checked_fusion,"enabled",return_value=True) as allow:
            for n,rows,choice in ((0,32,0),(32,0,0),(16,257*16,0),(31,258*31,0),
                                  (32,256*32,64),(32,384*32+1,0),(64,300*64,0)):
                self.assertEqual(mm.choose(dev,opt,rows,n),choice)
            allow.assert_not_called()
            for rows in (32*256+1,9816,12249,32*384):
                self.assertEqual(mm.choose(dev,opt,rows,32),64)
                allow.assert_called_with("MAGI2_T8_FITQ_MID",dev,mm.triton)
            allow.return_value=False
            self.assertEqual(mm.choose(dev,opt,9816,32),0)
            allow.return_value=True
            sm.return_value=(8,9)
            self.assertEqual(mm.choose(dev,opt,9816,32),0)
            sm.return_value=(12,0)
            for mode,k in (("0",0),("128",128),("64",64)):
                os.environ["MAGI2_T8_FITQ_GEMM"]=mode
                self.assertEqual(mm.choose(dev,opt,9816,32),k)

    def test_dispatch(self):
        dev=torch.device("cuda",0)
        auto=SimpleNamespace(fast_grouped_mm=True,int4_kernel="auto")
        with patch.object(mm,"triton",object()),patch.object(mm,"_failed",set()), \
                patch.object(torch.version,"hip",None),patch.dict(os.environ,{"MAGI2_T8_FITQ_GEMM":"auto"}), \
                patch.object(torch.cuda,"get_device_capability",return_value=(12,0)) as sm:
            self.assertEqual(mm.choose(dev,auto,3*256,3),64)
            self.assertEqual(mm.choose(dev,auto,3*256+1,3),0)
            self.assertEqual(mm.choose(dev,auto,0,3),0)
            sm.return_value=(8,9)
            self.assertEqual(mm.choose(dev,auto,28,3),0)
            for env,expected in (("0",0),("64",64),("128",128)):
                os.environ["MAGI2_T8_FITQ_GEMM"]=env
                self.assertEqual(mm.choose(dev,auto,992,1),expected)
            self.assertEqual(mm.choose(torch.device("cpu"),auto,28,3),0)
            auto.fast_grouped_mm=False
            self.assertEqual(mm.choose(dev,auto,28,3),0)
            auto.fast_grouped_mm=True
            auto.int4_kernel="unpack"
            self.assertEqual(mm.choose(dev,auto,28,3),0)
            auto.int4_kernel="auto"
            mm._failed.add(dev)
            self.assertEqual(mm.choose(dev,auto,28,3),0)

    def test_compile_failure_only(self):
        compile_error=type("CompileError",(RuntimeError,),{"__module__":"triton.compiler"})
        bank=SimpleNamespace(code="fq2",unit=.01,decode=lambda p:p[0])
        x=torch.ones(2,16)
        parts=(torch.ones(1,16,16),None,None)
        with patch.object(mm,"_failed",set()),patch.object(mm,"launch") as kernel:
            def do():
                return mm.project(x,parts,grouped.prepare_groups((2,)),bank,64)
            for error in (RuntimeError,ValueError,torch.cuda.OutOfMemoryError):
                kernel.side_effect=error("test error")
                with self.assertRaises(error):do()
                self.assertFalse(mm._failed)
            stats={}
            with t8_int4.profile_fusion(stats):
                kernel.side_effect=compile_error("test compile error")
                with self.assertLogs(mm.__name__,level="WARNING"):
                    self.assertTrue(torch.equal(do(),x*16))
                self.assertIn(x.device,mm._failed)
            self.assertEqual(stats["fitq_fallbacks"],1)
            self.assertFalse(stats.get("fitq_fused_calls"))

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1","CUDA opt-in")
    def test_fused_cuda(self):
        if mm.triton is None or torch.version.hip or torch.cuda.get_device_capability()<(8,0):
            self.skipTest("Requires an Ampere or newer NVIDIA GPU and Triton")
        rng=torch.Generator(device="cuda").manual_seed(21526)
        sizes=(0,17,1,0,98,9)
        groups=grouped.prepare_groups(sizes)
        stats={}
        with t8_int4.profile_fusion(stats):
            for code in c.BANK_CODES:
                for k in (512,2048):
                    x=torch.randn(sum(sizes),k,device="cuda",dtype=torch.bfloat16,generator=rng)
                    q=torch.randint(-2**31,2**31,(len(sizes),8,k//16*c.CODES[code].words),
                                    device="cuda",generator=rng,dtype=torch.int32)
                    s=torch.rand(len(sizes),128,device="cuda",generator=rng)
                    bank=SimpleNamespace(code=code,unit=.01721)
                    ref=grouped.grouped_mm(x,c.unpack(q,s,code,bank.unit),groups)
                    for bn in (64,128):
                        with self.subTest(code=code,k=k,bn=bn):
                            actual=mm.project(x,(q,s,None),groups,bank,bn)
                            self.assertTrue(torch.equal(actual,ref))
        self.assertEqual(stats["fitq_fused_calls"],4*len(c.BANK_CODES))
        self.assertFalse(stats.get("fitq_fallbacks"))


class TestCodec(unittest.TestCase):
    def vectors(self,device):
        for name,expected in VECTORS.items():
            with self.subTest(name=name):
                fields=fixture(name)
                a=c.decode_bytes(fields,name)
                self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest()[:32],expected)
                t=torch.from_numpy(fields.view(np.int32)).reshape(2,1,-1)
                v=torch.linspace(.3,.9,32).reshape(2,16)
                ref=torch.from_numpy(a.reshape(2,3,16,16).transpose(0,2,1,3).reshape(2,16,48))
                ref=(ref.float()-c.CODES[name].center)*.0625*v[:,:,None]
                got=c.unpack(t.to(device),v.to(device),name,.0625,dtype=torch.float32)
                self.assertTrue(torch.equal(got.cpu(),ref))
                half=c.unpack(t[1].to(device),v[1].to(device),name,.0625)
                self.assertTrue(torch.equal(half.cpu(),ref[1].bfloat16()))

    def test_vectors(self):
        self.assertEqual(set(VECTORS),set(c.CODES))
        self.vectors("cpu")

    @unittest.skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1","CUDA opt-in")
    def test_gpu(self):
        self.vectors("cuda")
        x=torch.randn(5,2048,dtype=torch.bfloat16)
        sign=torch.randint(-2147483648,2147483647,(64,),dtype=torch.int32)
        for n in [512,1024]:
            self.assertTrue(torch.equal(c.rotate(x,sign,n),c.rotate(x.cuda(),sign.cuda(),n).cpu()))

    def test_sign_and_transform(self):
        x=torch.arange(128).float().reshape(2,64)
        signs=torch.tensor([-2147483647,-1],dtype=torch.int32)
        y=c.rotate(x,signs,32)
        z=x.clone()
        z[:,[0,31]]*=-1
        z[:,32:]*=-1
        h=torch.ones(1,1)
        for _ in range(5):h=torch.kron(h,torch.tensor([[1.,1.],[1.,-1.]]))
        torch.testing.assert_close(y,(z.view(4,32) @ h).view_as(z)*(32**-.5))
        with self.assertRaises(ValueError):c.rotate(x,signs,128)
        with self.assertRaises(ValueError):c.rotate(x,signs[:1],32)
        with self.assertRaises(ValueError):c.rotate(x.double(),signs,32)

    def test_invalid_fields(self):
        t=torch.zeros(1,c.CODES["fq5"].words,dtype=torch.int32)
        v=torch.ones(16)
        for fields in [(t,v,"fq6",0.),(t,v,"fq5",float("inf")),(t,v[:4],"fq5",.1),
                       (t.long(),v,"fq5",1.),(t[:,:2],v,"fq5",1.),(t,v.half(),"fq5",1.)]:
            with self.subTest(fields=fields[2:]),self.assertRaises(ValueError):c.unpack(*fields)

    def test_lora_bypasses_rotation(self):
        with TemporaryDirectory()as d:
            p=Path(d)/"core.safetensors"
            sign=torch.full((16,),-1,dtype=torch.int32)
            ws=torch.zeros(2,32*c.CODES["fq5"].words,dtype=torch.int32)
            scale=torch.ones(32)
            save_file({"proj.comfy_quant":quant(),"proj.weight":ws,
                       "proj.weight_scale":scale,"proj.weight_sign_in":sign},p)
            with safe_open(p,framework="pt")as f:
                mat=fitq.Layer(f,p,"cpu").matrix(f,"proj.weight",(32,512),None)
                layer=stream.Projector(SimpleNamespace(out_features=32,num_modality=1),mat,"proj.weight")
                x=torch.randn(5,512,dtype=torch.bfloat16)
                captured=[]
                def delta(a,b):
                    captured.append(a)
                    b.add_(a[:,:32])
                with patch.object(layer,"lora",return_value=delta):
                    got=layer(x,2)
                self.assertTrue(torch.equal(torch.cat(captured),x))
                ref=c.rotate(x,sign,512) @ mat.materialize(0,32,"cpu").T + x[:,:32]
                self.assertTrue(torch.equal(got,ref))
                with self.assertRaises(ValueError):mat.materialize(1,32,"cpu")
                self.assertTrue(torch.equal(mat.materialize(16,32,"cpu"),mat.materialize(0,32,"cpu")[16:]))

    def test_head_spans(self):
        bank=object.__new__(fitq.HeadBank)
        bank.parts=[torch.arange(256)+i*256 for i in range(32)]
        bank._file_parts=[("a",i*4096,4,False) if i%2==0 else None for i in range(32)]
        for h in [0,2,9,10,15]:
            start=h*256+250
            a,b=bank.read(start,start+6)
            self.assertEqual(a[0].item(),h*512+250)
            self.assertEqual(b[-1].item(),h*512+511)
            self.assertEqual(bank.read_file_specs(start,start+6),[("a",2*h*4096+1000,24),None])
        for span in [(0,0),(255,257),(-1,0),(4096,4097),(9,8)]:
            with self.assertRaises(ValueError):bank.read(*span)

    def test_checkpoint(self):
        with TemporaryDirectory() as d:
            root=Path(d)/ckpt.FITQ_NAME
            root.mkdir(parents=True)
            p=root/ckpt.FITQ_MANIFEST
            self.assertEqual(ckpt.index_file(root).name,ckpt.MODEL_INDEX)
            config=dict(hidden_size=6144,num_layers=40,moe=dict(moe_layers=list(range(2,38)),
                        num_heads=16,num_experts=256,top_k=8))
            options=dict(manifest=ckpt.FITQ_MANIFEST,quant_method="fitq2_mhl_moe",version="2.0")
            (root/"config.json").write_text(json.dumps(dict(config,quantization_config=options)))
            banks=[dict(file=f"moe_layer_{i:02d}.safetensors",bytes=12,layer_idx=i,num_heads=16,
                        code_w13="fq2",code_w2="fq2") for i in range(2,38)]
            meta=dict(format="magi2-fitq2-v1",variant="flagship",model_config=config,moe_shards=banks,
                      core_shard=dict(file="core.safetensors",bytes=12))
            p.write_text(json.dumps(meta))
            self.assertEqual(ckpt.index_file(root),p)
            with self.assertRaisesRegex(FileNotFoundError,"core.safetensors"):weights.inspect_checkpoint(root)
            (root/"core.safetensors").write_bytes(b"0"*12)
            with self.assertRaisesRegex(FileNotFoundError,"moe_layer_02"):weights.inspect_checkpoint(root)
            banks[0]["file"]="../outside.safetensors"
            p.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"Invalid FITQ shard"):weights.inspect_checkpoint(root)
            stats=root.parent.parent/"MAGI-2-INT4-ConvRot"/ckpt.AUDIO_STATS
            stats.parent.mkdir()
            stats.touch()
            self.assertEqual(ckpt.audio_stats(root),stats)
            (root/ckpt.AUDIO_STATS).touch()
            self.assertEqual(ckpt.audio_stats(root),root/ckpt.AUDIO_STATS)

    def test_head_residency(self):
        # Key sorting places head 10 before head 2. Adjacent physical pages
        # must never be treated as one sequential 4096-expert bank.
        widths = (20*4096,8*4096)
        order = sorted(range(16),key=str)
        for rotate in (False, True):
            owner=weights.HostCache(.005)
            owner.rotate_rows=rotate
            owner.row_pool={} if rotate else None
            owner.fitq_row_bytes=2*sum(widths)
            def fake(stride):
                offsets=[8192+order.index(h)*256*stride for h in range(16)]
                parts=[v for a in offsets for v in (("x",a,stride,False),None)]
                return SimpleNamespace(row_owner=owner,_file_parts=parts,
                    _source_stat=SimpleNamespace(st_dev=1,st_ino=2,st_size=3,st_mtime_ns=4))
            gate,down=map(fake,widths)
            h=10
            a=h*256+24
            spans=[(h,a,a+3,[3,19,1],0,23)]
            budget=owner.remaining
            with patch.object(fitq,'_host_headroom',return_value=0):
                self.assertIsNone(fitq.attach_rows(gate,down,spans,None,exclude={a+1}))
                self.assertEqual((owner.ram_used,owner.remaining,len(owner.row_layers)),(0,budget,0))
            with patch.object(fitq,'_host_headroom',return_value=budget):
                rows=fitq.attach_rows(gate,down,spans,None,exclude={a+1})
            self.assertEqual(len(rows.table),2)
            self.assertNotIn(a+1,rows.table)
            self.assertEqual(budget-owner.remaining,(2+2*int(rotate))*sum(widths))
            self.assertEqual(owner.ram_used,budget-owner.remaining)
            saved={}
            for bank,stride in zip((gate,down),widths):
                payload=bank._file_parts[2*h][1]+24*stride
                saved[stride]=payload
                active=(3,[(0,1),(2,3)])
                self.assertIsNone(rows.plan(rows.identity,payload+256*stride,a,3,stride,active))
                self.assertIsNone(rows.plan(None,payload,a,3,stride,active))
                self.assertFalse(rows.matches(payload,h*256+255,3,stride))
                job=rows.plan(rows.identity,payload,a,3,stride,active)
                block=memoryview(bytearray(b"a"*stride+b"b"*stride+b"c"*stride))
                self.assertEqual(job.complete(block),(2*stride,0))
            owner.frozen=True
            self.assertIs(fitq.attach_rows(gate,down,spans,None,exclude={a+1}),rows)
            for stride in widths:
                job=rows.plan(rows.identity,saved[stride],a,3,stride,active)
                self.assertFalse(job.missing)
                view=memoryview(bytearray(stride*3))
                self.assertEqual(job.complete(view),(0,2*stride))
                self.assertEqual(view,b"a"*stride+b"\0"*stride+b"c"*stride)
            if rotate:
                fitq.attach_rows(gate,down,[(h,a+4,a+5,[8],0,8)],None)
                self.assertEqual(rows.rotation.finish(rows,cancel=True),0)
                self.assertEqual(set(rows.table),{a,a+2})

    def test_scale_budget(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"core.safetensors"
            save_file({"v":torch.zeros(12)},p)
            cache=weights.HostCache(0)
            self.assertEqual(fitq._plan_scales(None,p,cache),36*16*256*(4096+512)*4)
            cache.vram_remaining=4*1024**2
            with patch.dict(os.environ,{"MAGI2_T8_BULK_CACHE":"0"}):
                self.assertEqual(fitq._plan_scales(None,p,cache),36*16*256*(4096+512)*4-cache.vram_remaining)
                self.assertEqual(cache._gpu_keys,{"block.layers.2.mlp.heads.0.w13.s_row"})
