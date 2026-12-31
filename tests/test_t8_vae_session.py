"""Shared native video and audio VAEs. No ComfyUI or GPU required."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gc
import os
import unittest
import weakref
from unittest.mock import Mock,patch

import torch
from backend import t8_vae_session as leases, t8_comfy_io as io


class Patcher:
    def __init__(self,model,load_device,offload_device):
        self.model=model
        self.placement=(load_device,offload_device)


class PoolTests(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(TemporaryDirectory()))
        self.video=self.root/'video'
        self.audio=self.root/'sound.pyt'
        self.video.mkdir()
        for p in (self.video/'config.json',self.video/'model.safetensors',self.audio):
            p.write_bytes(b'fake')
        self.pool=leases.DecoderPool()
        stack.enter_context(patch.dict(os.environ,MAGI2_T8_REUSE_VAE='1'))
        self.mm=SimpleNamespace(load_models_gpu=Mock())
        self.host=stack.enter_context(patch.object(leases,'_host',return_value=(self.mm,Patcher)))
        self.vload=stack.enter_context(patch('backend.turbo_vaed.load_decoder',side_effect=lambda *a:torch.nn.Linear(2,2)))
        self.aload=stack.enter_context(patch('backend.ear_vae.load_decoder',side_effect=lambda *a:torch.nn.Linear(1,1)))
        self.interrupt=Mock()
        self.vdecode=stack.enter_context(patch('backend.media.decode_video',return_value=torch.rand(25,32,32,3)))
        self.adecode=stack.enter_context(patch('backend.media.decode_audio',return_value={
            'waveform':torch.rand(1,2,93000),'sample_rate':44100}))

    def new(self,i=0,video=None):
        samples=(torch.randn(48,7,2,2),torch.randn(128,64),12.5,self.root/f'stats-{i}')
        return io.split(samples, video or self.video,self.audio,256,lambda budget:('cpu',self.interrupt),pool=self.pool)

    @staticmethod
    def run_pair(row):
        x,v,u,a,_=row
        return v.decode(x['samples']),a.decode(u['samples'])

    def test_reuses_weights_but_decodes_each_job_with_its_own_statistics(self):
        rows=[self.new(i) for i in range(4)]
        self.host.assert_not_called()
        seen=weakref.ref(rows[0][1].shared_decoder)
        for i in (0,3,2,1):
            v,w=self.run_pair(rows[i])
            self.assertEqual(w.shape,(1,88200,2))
            self.assertEqual(v.shape,(1,25,32,32,3))
            self.assertEqual(self.adecode.call_args.args[1],self.root/f'stats-{i}')
        self.assertEqual(self.vload.call_count,1)
        self.assertEqual(self.aload.call_count,1)
        self.assertEqual(self.vdecode.call_count,4)
        self.assertEqual(self.adecode.call_count,4)
        self.assertEqual(self.mm.load_models_gpu.call_count,8)
        for decoder in (self.vdecode,self.adecode):
            self.assertEqual(len({id(c.kwargs['decoder']) for c in decoder.call_args_list}),1)
        rows.clear()
        gc.collect()
        self.assertIsNone(seen())
        self.assertFalse(self.pool._entries)

    def test_disabled_or_one_shot_or_missing_host(self):
        one=self.new()
        self.run_pair(one)
        two=self.new()
        with patch.dict(os.environ,MAGI2_T8_REUSE_VAE='0'):
            self.run_pair(one)
        self.host.return_value=None
        self.run_pair(two)
        self.vload.assert_not_called()
        self.aload.assert_not_called()
        for call in [*self.vdecode.call_args_list,*self.adecode.call_args_list]:
            self.assertNotIn('decoder',call.kwargs)

    def test_invalidation_and_independent_paths(self):
        a,b=self.new(),self.new()
        self.run_pair(a)
        (self.video/'config.json').write_bytes(b'larger configuration')
        self.run_pair(b)
        self.assertEqual(self.vload.call_count,2)
        self.assertEqual(self.aload.call_count,1)
        other=self.new(video=self.root/'alternative')
        self.assertIsNot(a[1].shared_decoder,other[1].shared_decoder)
        self.assertIs(a[3].shared_decoder,other[3].shared_decoder)
        self.audio.write_bytes(b'new weights')
        self.run_pair(b)
        self.assertEqual(self.aload.call_count,2)

    def test_failed_load_and_decode_do_not_poison_next_attempt(self):
        one,two=self.new(),self.new()
        self.mm.load_models_gpu.side_effect=RuntimeError('host error')
        with self.assertRaisesRegex(RuntimeError,'host error'):self.run_pair(one)
        self.assertIsNone(one[1].shared_decoder.patcher)
        self.mm.load_models_gpu.side_effect=None
        self.adecode.side_effect=InterruptedError()
        with self.assertRaises(InterruptedError):self.run_pair(two)
        self.assertIsNone(two[3].shared_decoder.patcher)
        self.adecode.side_effect=None
        self.run_pair(one)
        self.assertEqual(self.vload.call_count,2)
        self.assertEqual(self.aload.call_count,2)

    def test_interrupt_before_allocation_and_changed_weights(self):
        one,two=self.new(),self.new()
        self.interrupt.side_effect=InterruptedError()
        with self.assertRaises(InterruptedError):self.run_pair(one)
        self.vload.assert_not_called()
        self.interrupt.side_effect=None
        self.vload.side_effect=lambda *a:(self.video/'model.safetensors').write_bytes(b'replaced')
        with self.assertRaisesRegex(RuntimeError,'发生变化'):self.run_pair(two)
        self.assertIsNone(two[1].shared_decoder.patcher)
        self.vdecode.assert_not_called()
