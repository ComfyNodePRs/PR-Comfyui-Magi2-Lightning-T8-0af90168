"""Bounded private safetensor views, including the lifetime of adapter weights."""
import gc
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from backend import t8_win_maps as wm, t8_bulk


class TestViews(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name)/'core.safetensors'
        self.data={f'x{i}':torch.arange(528384).reshape(516,1024).to(dtype)
                   for i,dtype in enumerate((torch.float32,torch.int32,torch.bfloat16,torch.float16))}
        self.data.update(tiny=torch.zeros(3,dtype=torch.uint8),unused=torch.empty((2,0)),
                         one=torch.tensor(7.),other=torch.full((1,160000),4,dtype=torch.int64))
        save_file(self.data,self.p,metadata={'role':'core'})
        ctx=patch.object(wm,'enabled',return_value=True)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_reads_survive_close_and_are_private(self):
        with wm.core(self.p) as x:
            self.assertEqual(set(self.data),set(x.keys()))
            self.assertEqual(x.metadata()['role'],'core')
            with self.assertRaises((KeyError,SafetensorError)):x.get_tensor('missing')
            for name,y in self.data.items():
                t=x.get_tensor(name)
                self.assertTrue(torch.equal(t,y))
                self.assertEqual(tuple(x.get_slice(name).get_shape()),tuple(y.shape))
                self.assertEqual((t.shape,t.dtype),(y.shape,y.dtype))
                self.assertTrue(t.is_contiguous())
            tensor=x.get_tensor('x1')
            view=tensor[2:18,3:11]
            second=x.get_tensor('x1')
        del t,tensor,x
        gc.collect()
        self.assertTrue(torch.equal(view,second[2:18,3:11]))
        view.fill_(42)
        self.assertTrue(torch.equal(second,self.data['x1']))
        with safe_open(self.p,framework='pt',device='cpu')as f:
            self.assertTrue(torch.equal(f.get_tensor('x1'),self.data['x1']))
        del view,second

    def test_offset_validation(self):
        with wm.core(self.p)as x:
            if not isinstance(x,wm._Slices):
                self.skipTest('positional safetensors backend unavailable')
            lo,hi=x._offsets['x0']
            with patch.dict(x._offsets,{'x0':(lo,hi+4)}):
                with self.assertRaises(ValueError):x.get_tensor('x0')
        with patch('backend.weights._tensor_offsets',return_value={}):
            with self.assertRaises(ValueError):
                with wm.core(self.p):pass

    def test_compatibility_and_errors(self):
        def legacy(filename,framework='pt',device='cpu'):
            return safe_open(filename,framework=framework,device=device)
        with patch.object(wm,'safe_open',legacy):
            with wm.core(self.p)as x:self.assertTrue(torch.equal(x.get_tensor('x1'),self.data['x1']))
            with wm.header(self.p)as h:self.assertEqual(len(h.keys()),len(self.data))
        with patch.object(wm,'safe_open',side_effect=TypeError('wrong dtype')):
            with self.assertRaisesRegex(TypeError,'wrong dtype'):wm.header(self.p)
        with wm.core(self.p,active=False) as x:self.assertNotIsInstance(x,wm._Slices)
        self.p.write_bytes(b'not a model')
        with self.assertRaises(SafetensorError):
            with wm.core(self.p):pass

    def test_change_detected(self):
        from backend import weights
        original=weights._tensor_offsets
        def mismatch(*args):
            offsets=original(*args)
            t=os.stat(self.p).st_mtime_ns
            os.utime(self.p,ns=(t,t+2000000000))
            return offsets
        with patch.object(weights,'_tensor_offsets',mismatch):
            raw,pos=wm._open(self.p,True)
            del raw
            if not pos:self.skipTest('positional safetensors backend unavailable')
            with self.assertRaises(OSError):
                with wm.core(self.p):pass

    def _unaligned(self, device):
        records={}
        offset=0
        types={'x0':'F32','x1':'I32','x2':'BF16','x3':'F16'}
        payload=[]
        for k,dtype in types.items():
            tensor=self.data[k]
            tag=k+'_meta'
            records[tag]=dict(dtype='U8',shape=[1],data_offsets=[offset,offset+1])
            payload.append(bytes([73]))
            offset+=1
            records[k]=dict(dtype=dtype,shape=list(tensor.shape),data_offsets=[offset,offset+tensor.nbytes])
            payload.append(tensor.view(torch.uint8).numpy().tobytes())
            offset+=tensor.nbytes
        hdr=json.dumps(records,separators=(',',':')).encode()
        hdr+=b' '*(-len(hdr)%8)
        blob=len(hdr).to_bytes(8,'little')+hdr+b''.join(payload)
        self.p.write_bytes(blob)
        windows={k:[i+8+len(hdr)for i in records[k]['data_offsets']]for k in types}
        block=torch.frombuffer(bytearray(blob),dtype=torch.uint8)
        if device=='cuda':block=block.pin_memory()
        with wm.core(self.p)as h:
            if not isinstance(h,wm._Slices):self.skipTest('positional backend unavailable')
            for k in types:
                v=h.get_tensor(k)
                self.assertTrue(torch.equal(v.view(torch.uint8),self.data[k].view(torch.uint8)))
                self.assertTrue(torch.equal(v.to(device).cpu(),self.data[k]))
            with patch.object(h,'get_tensor',side_effect=AssertionError('materialized metadata')):
                plan=t8_bulk.prepare(h,windows)
                self.assertIsNone(t8_bulk.prepare(h,dict(x1=(1,999))))
            self.assertEqual(set(plan),set(windows))
            if device=='cuda':
                actual=t8_bulk.upload(block,plan,device)
            else:
                actual={k:t8_bulk.transfer(block,spec,device) for k,spec in plan.items()}
            for k,v in actual.items():
                self.assertTrue(torch.equal(self.data[k],v.cpu()))
                self.assertEqual(v.data_ptr()%v.element_size(),0)
                self.assertTrue(v.is_contiguous())
        self.assertEqual(blob,self.p.read_bytes())

    def test_mixed_alignment(self):
        self._unaligned('cpu')

    def test_direct_rows_never_map_payload_or_change_cached_weights(self):
        from backend import weights
        from backend.t8_unmap import FileRows
        stem='block.layers.2.mlp.moe_mlp.W_gate_up'
        meta=dict(format='convrot_w4a4',num_experts=4)
        bank=stem+'.weight'
        scale=stem+'.weight_scale'
        tensors={bank:torch.arange(512).to(torch.int8).view(4,8,16),
                 scale:torch.randn(4,8,1),
                 stem+'.comfy_quant':torch.tensor(list(json.dumps(meta).encode()),dtype=torch.uint8)}
        save_file(tensors,self.p)
        with wm.core(self.p)as h:
            self.assertIsNone(wm.direct(h,bank,self.p,None,4))
        with wm.layer(self.p)as h,patch.object(weights,'windows_readinto',return_value=True):
            if not isinstance(h,wm._Slices):self.skipTest('pread unavailable')
            self.assertIsNone(wm.direct(h,bank,self.p,None,8))
            with self.assertRaisesRegex(ValueError,'source'):wm.direct(h,bank,self.p.with_suffix('.other'),None,4)
            with patch.object(h,'get_tensor',wraps=h.get_tensor)as read:
                matrix=weights.Matrix(h,stem,(4,8,32),source=self.p)
                self.assertEqual([c.args[0]for c in read.call_args_list],[stem+'.comfy_quant'])
            self.assertTrue(all(isinstance(x,FileRows)for x in matrix.parts))
            before=matrix.parts[:]
            matrix.release_map(None)
            self.assertEqual(matrix.parts,before)
            self.assertTrue(all(spec[0]==str(self.p)for spec in matrix._file_parts))
            owner=weights.HostCache(0)
            self.assertIsNone(wm.direct(h,bank,self.p,owner,4))
            owner.row_limit=2
            owner._gpu_keys={bank}
            self.assertIsNone(wm.direct(h,bank,self.p,owner,4))
            owner._gpu_keys.clear()
            self.assertIsInstance(wm.direct(h,bank,self.p,owner,4),FileRows)
            self.assertIsNone(wm.direct(h,scale,self.p,owner,4))
            owner.frozen=True
            self.assertIsInstance(wm.direct(h,scale,self.p,owner,4),FileRows)
            owner.tensors[scale]=tensors[scale]
            self.assertIsNone(wm.direct(h,scale,self.p,owner,4))
            other=weights.Matrix(h,stem,(4,8,32),owner,source=self.p)
            other.release_map(owner)
            self.assertIsInstance(other.parts[0],FileRows)
            self.assertIs(other.parts[1],tensors[scale])
            self.assertIsNone(other._file_parts[1])
            owner.ram_codec=True
            self.assertIsNone(wm.direct(h,bank,self.p,owner,4))
        for key,part in zip((bank,scale),matrix.parts):
            self.assertTrue(torch.equal(part[1:3].load(),tensors[key][1:3]))
        with self.p.open('ab')as f:f.write(b'!')
        with self.assertRaises(OSError):matrix.parts[0].load()

    def test_cached_metadata_rechecks_header_bytes(self):
        stamp=self.p.stat().st_mtime_ns
        with patch.object(wm,'header',wraps=wm.header)as calls:
            tags,count=wm.header_info(self.p)
            self.assertEqual(tags,{'role':'core'})
            tags['role']='edited outside'
            self.assertEqual(wm.header_info(self.p),({'role':'core'},count))
            self.assertEqual(calls.call_count,1)
            with self.p.open('r+b')as f:
                n=int.from_bytes(f.read(8),'little')
                buf=f.read(n)
                self.assertEqual(buf.count(b'core'),1)
                f.seek(8)
                f.write(buf.replace(b'core',b'test'))
            os.utime(self.p,ns=(stamp,stamp))
            self.assertEqual(wm.header_info(self.p),({'role':'test'},count))
            self.assertEqual(calls.call_count,2)
        for invalid in (b'bad',b'x'*10):
            self.p.write_bytes(invalid)
            with self.assertRaises(ValueError):wm.header_info(self.p)

    def test_shared_header_once_per_run(self):
        shared=wm.SharedCore(self.p)
        with patch.object(wm,'_open',wraps=wm._open)as opened:
            with shared.open()as a:
                if not isinstance(a,wm._Slices):self.skipTest('pread unavailable')
                view=a.get_tensor('x1')
                self.assertTrue(torch.equal(a.get_tensor('one'),self.data['one']))
            for _ in range(8):
                with shared.open()as b:
                    self.assertIs(a,b)
                    self.assertTrue(torch.equal(view,b.get_tensor('x1')))
            self.assertEqual(opened.call_count,1)
        shared.close()
        self.assertTrue(a._file.closed)
        self.assertTrue(torch.equal(view,self.data['x1']))
        shared.close()
        with self.assertRaisesRegex(RuntimeError,'Closed'):
            with shared.open():pass
        del view,a,b

    def test_reject_modified_core_and_close_on_failure(self):
        shared=wm.SharedCore(self.p)
        with shared.open()as h:
            if not isinstance(h,wm._Slices):self.skipTest('pread unavailable')
        t=self.p.stat().st_mtime_ns
        os.utime(self.p,ns=(t,t+3000000000))
        with self.assertRaisesRegex(OSError,'changed'):
            with shared.open():pass
        self.assertTrue(h._file.closed)
        other=wm.SharedCore(self.p)
        with self.assertRaisesRegex(ValueError,'test error'):
            with other.open()as a:
                raise ValueError('test error')
        self.assertTrue(a._file.closed)

    def test_signed_packed_map(self):
        value=torch.arange(2**20).to(torch.int8).reshape(256,4096)
        save_file({'signed':value},self.p)
        with wm.layer(self.p)as h:
            if not isinstance(h,wm._Slices):self.skipTest('pread unavailable')
            self.assertEqual(h.tensor_spec('signed'),(torch.int8,(256,4096),1,2**20))
            with patch.object(wm.mmap,'mmap',wraps=wm.mmap.mmap)as mm:
                tensor=h.get_tensor('signed')
                self.assertEqual(mm.call_count,1)
            self.assertEqual(tuple(tensor.shape),tuple(value.shape))
        self.assertTrue(torch.equal(tensor,value))
        del tensor

    @unittest.skipUnless(os.getenv('T8_MAGI2_TEST_CUDA')=='1','run on the isolated CUDA host')
    def test_mixed_alignment_cuda(self):
        self._unaligned('cuda')
