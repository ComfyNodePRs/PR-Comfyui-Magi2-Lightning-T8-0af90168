"""Bounded staging, bit-exact optional compression and fallback behaviour."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import math
import os
import tempfile
import threading

import torch
from backend import t8_core_read as core, t8_bf_store as store, t8_bf_cache as bits
from backend import t8_win_maps as wm, t8_bulk as bulk
from backend.weights import Swap


class MockHeader:
    def __init__(self,spec):
        self.spec = spec

    def keys(self):
        return list(self.spec)

    def get_slice(self,key):
        dtype,shape = self.spec[key]
        return SimpleNamespace(get_dtype=lambda:dtype,get_shape=lambda:shape)

    def get_tensor(self,key):
        return key


class Windows(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = self.source = Path(temp.name)/"core.safetensors"
        self.keys = tuple(f"block.layers.{i}.mlp.split_linear.weight" for i in range(1,7))
        self.bytes = core.MIB
        self.offsets = {k:(i*self.bytes+7,(i+1)*self.bytes+7) for i,k in enumerate(self.keys)}
        p.write_bytes(b"padding"+b"".join(bytes([i+1])*self.bytes for i in range(6))+bytes(4096))
        f = p.open("rb")
        self.addCleanup(f.close)
        meta = MockHeader({k:("I32",(512,512)) for k in self.keys})
        self.handle = wm._Slices(meta,f,self.offsets)
        self.cache = SimpleNamespace(tensors={self.keys[4]:object()},core_read_bytes=0,core_reads=0,
                    core_identity=bulk._identity(p.stat()),core_slots=torch.empty(4*core.MIB,dtype=torch.uint8).chunk(2))
        self.pending = set()

    def read(self,reader,block,spans,path,stat):
        self.assertIsNot(threading.current_thread(),threading.main_thread())
        idx = block.data_ptr()
        self.assertFalse(self.pending)
        self.pending.add(idx)
        try:
            with path.open("rb")as f:
                for dst,n,pos in spans:
                    f.seek(pos)
                    self.assertEqual(f.readinto(memoryview(block.numpy())[dst:dst+n]),n)
        finally:
            reader.close()
            self.pending.remove(idx)

    def test_overlapping_windows(self):
        plans=core.schedule(self.handle,self.cache,self.source.stat().st_size)
        self.assertEqual(sorted(plans),[2,3,4,6])
        self.assertFalse(core.schedule(self.handle,self.cache,self.source.stat().st_size,self.bytes))
        with patch.object(bulk,"populate",self.read), core.opened(self.handle,self.source,self.cache) as r:
            old=None
            for i in range(9):
                h=r.at(i)
                if old is not None:
                    with self.assertRaises(RuntimeError):
                        old.get_tensor(self.keys[2])
                if i not in plans:
                    self.assertIs(h,self.handle)
                    continue
                old=h
                t=h.get_tensor(self.keys[i-1])
                self.assertEqual(tuple(t.shape),(512,512))
                self.assertEqual(t.data_ptr()%4,3)
                self.assertTrue(torch.all(t==0x01010101*i))
                self.assertEqual(h.keys(),list(self.keys))
                self.assertEqual(h.get_tensor("metadata"),"metadata")
            self.assertEqual(self.cache.core_reads,4)
            self.assertEqual(self.cache.core_read_bytes,4*(core.MIB+4096))
        self.assertFalse(self.pending)

    def test_fixed_long_expert_sum_boundaries(self):
        from backend import stream, t8_branch_sum, t8_projections
        class Source:
            is_cuda = True
            device = torch.device("cuda",0)
            dtype = torch.bfloat16
            def __init__(self,n):self.n = n
            def __len__(self):return self.n
        def choose(n, memory=3, key="hot_rows", mode="auto", fmt="fitq2", full="full"):
            options=Swap(projection_policy="per_clip",io_profile="windows_nvme",ram_policy=key,
                         int4_kernel=mode,expert_policy=full)
            with patch.object(stream,"_cuda_headroom",return_value=memory*1024**3), \
                    patch.object(t8_branch_sum,"StreamingSum",return_value="stream"), \
                    patch.object(t8_projections,"CompactSum",return_value="compact") as packed, \
                    patch.object(t8_projections,"BranchSum",return_value="short"):
                constructor,ordered=stream._accumulator(Source(n),options,8,512,SimpleNamespace(fmt=fmt))
                if not ordered:return None
                result=constructor(None,None)
                if result=="compact"and packed.call_args.kwargs.get("serial"):return "serial"
                return result
        with patch.dict(os.environ,{},clear=False),patch.object(t8_branch_sum,"_round",object()), \
                patch.object(t8_branch_sum,"triton",object()),patch.object(torch.version,"hip",None):
            os.environ.pop("MAGI2_T8_COMPACT_SUM",None)
            self.assertEqual(choose(12288),"short")
            for n in (12289,14448,41758,49152):
                self.assertEqual(choose(n),"serial")
                self.assertEqual(choose(n,key="fitq_stream"),"serial")
                self.assertEqual(choose(n,memory=1),"stream")
            for n in (49153,81723,86016):
                self.assertEqual(choose(n),"stream")
                self.assertEqual(choose(n,fmt="convrot_w4a4"),"stream")
            self.assertIsNone(choose(86017))
            self.assertIsNone(choose(14448,key="standard"))
            self.assertIsNone(choose(14448,mode="fused"))
            os.environ["MAGI2_T8_COMPACT_SUM"]="0"
            self.assertIsNone(choose(14448))

    def test_long_single_clip_linear_chunk(self):
        from dataclasses import replace
        from backend import memory
        options=Swap(experts_per_batch=128,token_chunk=4096,ram_cache_gb=8,
                     vram_cache_gb=0,io_profile="windows_nvme",attention="sage_fine",
                     io_window="wide256",ram_policy="fitq_stream",projection_policy="per_clip")
        def run(o=options,n=81723,free=10.5,arch=(12,0)):
            base=memory.fit_limits(o,n,32,free)
            actual=memory._long_clip_chunk(o,base,n,free,arch)
            self.assertEqual(replace(actual,token_chunk=base.token_chunk),base)
            self.assertLessEqual(actual.token_chunk,o.token_chunk)
            return actual.token_chunk
        self.assertEqual(run(),512)
        normal=replace(options,vram_cache_gb=256,ram_cache_gb=16,ram_policy="hot_rows")
        self.assertEqual(run(normal,n=41758,free=22.5),512)
        self.assertEqual(run(normal,n=81723,free=22.5),512)
        self.assertEqual(run(arch=(8,9)),256)
        self.assertEqual(run(n=83001),256)
        self.assertEqual(run(n=78599),256)
        self.assertEqual(run(replace(options,ram_policy="hot_rows")),256)
        self.assertEqual(run(free=10.24),256)
        self.assertEqual(run(replace(options,token_chunk=256)),256)
        self.assertEqual(run(replace(options,attention="dense")),256)
        self.assertEqual(run(replace(options,int4_kernel="aligned")),256)
        self.assertEqual(run(replace(options,io_window="wide128")),256)
        self.assertEqual(run(replace(options,ram_policy="rotating_rows")),256)

    def test_low_vram_headroom(self):
        from dataclasses import replace
        p=Swap(experts_per_batch=8,ram_policy="fitq_stream",projection_policy="per_clip",
               io_profile="windows_nvme",io_window="wide256")
        def limit(opt=p,n=82000,free=3072):
            return core.routed_limit(opt,n,16,512,8,free*core.MIB)
        self.assertEqual(limit(),16384)
        self.assertEqual(limit(free=2944),8192)
        for n in [0,16384,32767,86017]:
            self.assertEqual(limit(n=n),0)
        for opt in (replace(p,io_window="standard"),replace(p,experts_per_batch=32),
                    replace(p,ram_policy="hot_rows"),replace(p,prefetch=False),replace(p,int4_kernel="aligned")):
            self.assertEqual(limit(opt),0)
        self.assertEqual(limit(free=2599),0)

    def test_safety(self):
        with patch.object(bulk,"populate",side_effect=OSError("short read")),core.opened(self.handle,self.source,self.cache)as r:
            for i in range(6):self.assertIs(r.at(i),self.handle)
            self.assertTrue(r.disabled)
            self.assertEqual(self.cache.core_reads,0)
        with core.opened(self.handle,self.source,self.cache) as r, self.assertRaises(RuntimeError):
            r.at(5)
        with patch.object(bulk,"populate",self.read),self.assertRaises(InterruptedError):
            with core.opened(self.handle,self.source,self.cache)as r:
                r.at(0);r.at(1)
                raise InterruptedError()
        self.assertFalse(self.pending)
        with self.source.open("ab")as f:f.write(b"x")
        with self.assertRaises(OSError),core.opened(self.handle,self.source,self.cache):
            pass

    def test_uncharged_or_frozen(self):
        self.assertEqual(Swap(ram_policy="fitq_stream").ram_policy,"fitq_stream")
        for frozen,remaining,vram in ((True,8,2),(False,2,0),(False,16,11)):
            cache = SimpleNamespace(direct_cache=True,device=torch.device("cuda"),frozen=frozen,
                                    remaining=remaining*store.G,vram_remaining=vram*store.G)
            core.reserve(self.handle,self.source,cache)
            self.assertFalse(hasattr(cache,"core_slots"))
            with core.opened(self.handle,self.source,cache) as r:
                self.assertIsNone(r)
        with patch.object(core,"_host_headroom",return_value=32*store.G),patch.object(core,"CHARGE",2**21+4096),patch.object(core,"SLOT",2**20):
            cache = SimpleNamespace(direct_cache=True,device=torch.device("cuda"),frozen=False,
                                    remaining=8*store.G,vram_remaining=0,ram_used=0)
            core.reserve(self.handle,self.source,cache)
            core.reserve(self.handle,self.source,cache)
            self.assertEqual(cache.ram_used,core.CHARGE)
            self.assertEqual(cache.remaining,8*store.G-core.CHARGE)
            self.assertEqual(len(cache.core_slots),2)
            self.assertEqual(cache.core_slots[1].data_ptr()-cache.core_slots[0].data_ptr(),core.SLOT)

    def test_illegal_and_incomplete_views(self):
        for spec in [(-1,3,torch.int32,(1,)),(0,7,torch.int32,(2,)),(0,12,torch.int32,(3,)),(0,4,torch.int32,(0,))]:
            window=core.Window(self.handle,torch.zeros(8,dtype=torch.uint8),{"k":spec},lambda:True)
            with self.assertRaises(ValueError):window.get_tensor("k")


class BitCacheTests(TestCase):
    def test_layout(self):
        self.assertEqual(bits.size(256),396)
        for n in (0,-256,True,1000):
            with self.assertRaises(ValueError):bits.size(n)
        for key,shape in store.SELECTED.items():
            ix=2 if "modality_" in key else 0
            self.assertTrue(store.match(f"block.layers.{ix}.{key}",shape))
            self.assertFalse(store.match(f"block.layers.40.{key}",shape))
            self.assertFalse(store.match(f"block.layers.{ix}.{key}",tuple(reversed(shape))))
            spans=list(store.ranges(shape))
            self.assertEqual(spans[0][0],0)
            self.assertEqual(spans[-1][1],shape[0])
            self.assertTrue(all(a[1]==b[0]for a,b in zip(spans,spans[1:])))
            self.assertEqual(sum(bits.size((e-a)*shape[1])for a,e in spans),bits.size(math.prod(shape)))
            self.assertTrue(all((e-a)*shape[1]*2<=bits.MAX_RAW for a,e in spans))

    def test_no_partial_publication(self):
        data={}
        steps=list(range(7))
        def read(slot,job):slot[0]=job
        def consume(slot,job):
            self.assertEqual(job,slot[0])
            data[job]=slot[0]
            if job==4:return False
        store.stream_batches(steps,([None],[None]),read,consume)
        self.assertEqual(list(data),steps[:5])
        with self.assertRaises(ValueError):
            store.stream_batches(steps,([None],),read,consume)

    @skipUnless(os.getenv("T8_MAGI2_TEST_CUDA")=="1" and torch.cuda.is_available() and
                callable(getattr(torch.cuda,"_compile_kernel",None)) and not torch.version.hip,"CUDA kernel test")
    def test_all_patterns_and_invalid_escapes(self):
        # Interleave every possible input with frequent exponent code words.
        x=torch.full((65536,64),1.)*0.03125
        x=x.to(device="cuda",dtype=torch.bfloat16)
        x.view(torch.int16)[:,0]=torch.arange(-32768,32768,device="cuda").short()
        y=bits.verified(x).to(x.device)
        flag=torch.zeros(1,dtype=torch.int32,device=x.device)
        out=torch.empty((512,64),device=x.device,dtype=x.dtype)
        bits.decode(y,out,flag,2048)
        self.assertEqual(flag.item(),0)
        self.assertTrue(torch.equal(out.view(torch.int16),x[32:544].view(torch.int16)))
        self.assertIsNone(bits.encode(torch.full_like(x,2.**15)))
        # An offset outside this packet must be rejected before any access.
        y[x.numel()//256*384:][:4].fill_(255)
        bits.decode(y,out,flag)
        self.assertNotEqual(flag.item(),0)
