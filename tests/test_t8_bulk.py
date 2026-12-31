"""GPU cache preload must be atomic, sector-aligned and bound to the source keys."""
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock
from contextlib import ExitStack

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_bulk as b


class LayoutTests(TestCase):
    def test_merge_neighbors_and_skip_trailing_partial_page(self):
        spans = dict(a=(256,1024),b=(1024,8200),c=(12288,14592),d=(32768,33344),e=(44111,44444))
        size,windows,parts=b.layout(spans,list(reversed(spans)),44445)
        self.assertEqual((size,windows),(20480,[(0,16384,0),(16384,4096,32768)]))
        self.assertEqual(parts,dict(a=(256,1024),b=(1024,8200),c=(12288,14592),d=(16384,16960)))
        self.assertIsNone(b.layout(spans,spans,44445,20000))
        self.assertIsNone(b.layout(spans,['e'],44445))
        for bad in [(100,100),(-1,6),(10,80222),(568,1344)]:
            self.assertIsNone(b.layout(dict(spans,y=bad),['a','y'],44445))
        self.assertIsNone(b.layout(spans,['bad'],44445))
        self.assertIsNone(b.layout({'m.moe_mlp.W_gate_up.weight':(1,8192)},['m.moe_mlp.W_gate_up.weight'],9000))

    def test_sorted_sector_bounds(self):
        rng = random.Random(777)
        for _ in range(80):
            where = rng.randrange(10000)
            offsets = {}
            for j in range(44):
                p = where + rng.randrange(16384)
                where = p + rng.randrange(1,9000)
                offsets[str(j)]=(p,where)
            size=where+rng.randrange(4096)
            n,spans,parts=b.layout(offsets,offsets,size)
            dst=last=0
            for start,m,off in spans:
                self.assertEqual(start,dst)
                self.assertEqual((m|off|start)&4095,0)
                self.assertLessEqual(off+m,size)
                self.assertGreaterEqual(off,last)
                dst+=m
                last=off+m
            self.assertEqual(n,dst)
            for key,(a,z) in offsets.items():
                if z>size//4096*4096:
                    self.assertNotIn(key,parts)
                    continue
                u,v=parts[key]
                hit=[(p+u-d,p+v-d) for d,m,p in spans if d<=u<v<=d+m]
                self.assertEqual(hit,[(a,z)])

    def test_windows_reject_wrong_tensor(self):
        f=mock.Mock()
        f.get_tensor.return_value=torch.zeros(16)
        self.assertIsNone(b.prepare(f,dict(test=(1,65))))
        self.assertIsNone(b.prepare(f,dict(test=(4,60))))
        self.assertIsNone(b.prepare(f,dict(test=(4,72))))
        f.get_tensor.return_value=torch.zeros(4,4).T
        self.assertIsNone(b.prepare(f,dict(test=(0,64))))
        with self.assertRaises(ValueError):b.aligned(torch.zeros(1),4096)

    def test_upload_is_fenced_on_runtime_failure(self):
        stream=mock.Mock()
        with mock.patch.object(torch.cuda,'current_stream',return_value=stream):
            with mock.patch.object(b,'view_into',side_effect=RuntimeError("failure")):
                with self.assertRaisesRegex(RuntimeError,'failure'):b.upload(None,{'a':None},'cuda')
        stream.synchronize.assert_called_once_with()


class AtomicRead(TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.folder=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.file=self.folder/'layer.safetensors'
        self.values=dict(a=torch.arange(256*1024,dtype=torch.float32),b=torch.arange(513*1024,dtype=torch.int32),
                         c=torch.arange(17003,dtype=torch.float32),d=torch.arange(40000,dtype=torch.uint8))
        save_file(self.values,str(self.file))
        self.handle=self.stack.enter_context(safe_open(self.file,framework='pt',device='cpu'))
        self.reader=mock.Mock()
        def read(view,spans):
            self.assertEqual(view.nbytes%4096,0)
            with self.file.open('rb') as f:
                for pos,n,off in spans:
                    f.seek(off)
                    self.assertEqual(f.readinto(view[pos:pos+n]),n)
        self.reader.read_many.side_effect=read
        self.stack.enter_context(mock.patch.object(b,'WindowsShard',return_value=self.reader))
        self.cache=SimpleNamespace(vram_remaining=9*1024**2,vram_used=13,tensors={},frozen=False,direct_cache=True,
                                   direct_cache_bytes=7,_gpu_keys={'a','b'},device=torch.device('cuda'))
        self.init=b.BulkCache(4*1024**2)
        self.init.slab=torch.empty(self.init.maximum+4096,dtype=torch.uint8)

    def test_success_uses_only_planned_keys_and_releases_slab(self):
        old=self.cache.vram_remaining
        def load(block,plan,device):
            self.assertEqual(block.data_ptr()%4096,0)
            return {k:b.view_into(block,spec).clone() for k,spec in plan.items()}
        with mock.patch.object(b,'upload',side_effect=load):
            self.init.fill(self.cache,self.file,self.handle)
            self.init.fill(self.cache,self.file,self.handle)
        self.reader.close.assert_called_once_with()
        self.init.slab.zero_()
        self.init.clear()
        self.assertIsNone(self.init.slab)
        self.assertEqual(set(self.cache.tensors),{'a','b'})
        size=sum(self.values[k].nbytes for k in self.cache.tensors)
        self.assertEqual(self.init.transferred,size)
        self.assertGreaterEqual(self.init.physical,size)
        # safetensors sorts by dtype. A non-selected tensor may separate
        # the two selected payloads even though their names are adjacent.
        self.assertIn(self.init.spans,(1,2))
        self.assertEqual(self.init.hits,1)
        self.assertEqual((self.cache.vram_used,self.cache.vram_remaining,self.cache.direct_cache_bytes),
                         (13+size,old-size,7+size))
        for k,v in self.cache.tensors.items():
            torch.testing.assert_close(v,self.values[k],atol=0,rtol=0)

    def test_failed_read_cannot_publish_any_weights(self):
        self.reader.read_many.side_effect=OSError('incomplete')
        with mock.patch.object(b,'upload') as upload,self.assertLogs(b.log,level='WARNING'):
            self.init.fill(self.cache,self.file,self.handle)
            self.init.fill(self.cache,self.file,self.handle)
        self.reader.close.assert_called_once_with()
        upload.assert_not_called()
        self.assertTrue(self.init.disabled)
        self.assertIsNone(self.init.slab)
        self.assertEqual((self.cache.tensors,self.cache.vram_used,self.cache.direct_cache_bytes),({},13,7))

    def test_failed_upload_leaves_whole_cache_unmodified(self):
        with mock.patch.object(b,'upload',side_effect=torch.cuda.OutOfMemoryError('oom')),self.assertLogs(b.log):
            self.init.fill(self.cache,self.file,self.handle)
        self.assertEqual(self.init.hits,0)
        self.assertEqual(self.cache.tensors,{})
        self.assertIsNone(self.init.slab)

    def test_insufficient_vram_or_frozen_can_never_read(self):
        old=self.cache.vram_remaining
        self.cache.vram_remaining=1
        self.init.fill(self.cache,self.file,self.handle)
        self.cache.vram_remaining=old
        self.cache.frozen=True
        self.init.fill(self.cache,self.file,self.handle)
        self.reader.read_many.assert_not_called()
        self.assertEqual(self.init.hits,0)

    def test_tail_page_is_neither_skipped_nor_read_past_eof(self):
        from backend.weights import _tensor_offsets
        st=self.file.stat()
        self.assertGreater(st.st_size%b.PAGE,0)
        offsets=_tensor_offsets(str(self.file),st.st_size,st.st_mtime_ns)
        groups=b.batches(offsets,self.values,st.st_size,3*1024**2)
        self.assertGreater(len(groups),1)
        seen=set()
        for n,windows,slices in groups:
            block=b.aligned(self.init.slab,n)
            b.populate(self.reader,block,windows,self.file,st)
            self.assertLessEqual(b.physical(windows,st.st_size),n)
            for k,spec in b.prepare(self.handle,slices).items():
                self.assertNotIn(k,seen)
                seen.add(k)
                torch.testing.assert_close(b.view_into(block,spec),self.values[k],atol=0,rtol=0)
        self.assertEqual(seen,set(self.values))
        self.assertEqual(b.batches({'a':(100,st.st_size+1)},['a'],st.st_size),[])

    def test_second_window_failure_keeps_cache_empty(self):
        self.init.maximum=3*1024**2
        with mock.patch.object(self.init,'_load',side_effect=[dict(a=1),None]):
            self.init.fill(self.cache,self.file,self.handle)
        self.assertEqual((self.init.hits,self.init.transferred,self.cache.tensors),(0,0,{}))
