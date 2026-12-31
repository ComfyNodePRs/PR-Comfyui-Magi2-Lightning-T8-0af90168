import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from backend.t8_layer_cache import Layers, identity
from backend.session import _release_cache


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'model.safetensors'
        self.path.write_bytes(b'initial')
        self.layer = torch.nn.Linear(3,3)
        self.cfg = object()
        self.shared = torch.rand(4)
        self.cache = SimpleNamespace(tensors={"x":self.shared,"block.layers.4.weight":self.layer.weight.detach()},
                                     row_layers={1:1},row_pool=object())
        self.layer.matrix = SimpleNamespace(fmt='convrot_w4a4',packed_cpu=None,names=['x'],parts=[self.shared])
        self.dev = torch.device('cpu')

    def test_limit_and_ownership(self):
        for limit in [0,11,12]:
            layers = Layers(limit)
            self.assertIsNone(layers.find(4,self.path,self.cache,self.cfg,self.dev))
            layers.register(4,identity(self.path),self.cache,self.cfg,self.dev,self.layer)
            got = layers.find(4,self.path,self.cache,self.cfg,self.dev)
            self.assertIs(got,self.layer if limit>=12 else None)
            self.assertLessEqual(layers.used,limit)
            layers.clear()
            self.assertFalse(layers.entries)
            self.assertEqual(layers.used,0)
        _release_cache(self.cache)
        self.assertFalse(self.cache.row_layers)
        self.assertIsNone(self.cache.row_pool)

    def test_cannot_pin_an_unowned_tensor_or_wrong_device(self):
        self.layer.matrix.parts = [self.shared.clone()]
        layers = Layers()
        layers.register(4,identity(self.path),self.cache,self.cfg,self.dev,self.layer)
        self.assertFalse(layers.entries)
        self.layer.matrix.parts = [self.shared]
        layers.register(4,identity(self.path),self.cache,self.cfg,torch.device('meta'),self.layer)
        self.assertFalse(layers.entries)

    def test_reject_changed_source(self):
        layers = Layers()
        st = identity(self.path)
        layers.register(4,st,self.cache,self.cfg,self.dev,self.layer)
        for cfg,cache in [(None,self.cache),(self.cfg,None)]:
            with self.assertRaises(RuntimeError):
                layers.find(4,self.path,cache,cfg,self.dev)
        self.path.write_bytes(b'changed during inference')
        with self.assertRaises(RuntimeError):
            layers.find(4,self.path,self.cache,self.cfg,self.dev)
        with self.assertRaises(RuntimeError):
            Layers().register(4,st,self.cache,self.cfg,self.dev,self.layer)

    def test_fitq_composite_lifetime(self):
        core=self.path.with_name("core.safetensors")
        core.write_bytes(b"unchanged")
        sources=(core,self.path)
        st=identity(sources)
        self.layer.matrix.fmt="fitq2"
        self.layer.matrix.auxiliary=(torch.zeros(4),torch.zeros(3,dtype=torch.int32))
        for n in (39,40):
            cache=Layers(n)
            cache.register(4,st,self.cache,self.cfg,self.dev,self.layer)
            found=cache.find(4,sources,self.cache,self.cfg,self.dev)
            self.assertIs(found,self.layer if n==40 else None)
            self.assertEqual(cache.used,40 if n==40 else 0)
        with self.assertRaises(RuntimeError):cache.find(4,self.path,self.cache,self.cfg,self.dev)
        core.write_bytes(b"changed core, bank stayed identical")
        with self.assertRaises(RuntimeError):cache.find(4,sources,self.cache,self.cfg,self.dev)
        with self.assertRaises(RuntimeError):Layers().register(4,st,self.cache,self.cfg,self.dev,self.layer)
        st=identity(sources)
        cache=Layers()
        cache.register(4,st,self.cache,self.cfg,self.dev,self.layer)
        self.path.write_bytes(b"changed bank, core stayed identical")
        with self.assertRaises(RuntimeError):cache.find(4,sources,self.cache,self.cfg,self.dev)

    def test_bf16_ownership(self):
        self.layer.matrix.fmt="bf16"
        cache=Layers()
        self.layer.matrix.parts=[self.shared.clone()]
        cache.register(4,identity(self.path),self.cache,self.cfg,self.dev,self.layer)
        self.assertEqual(cache.used,0)
        self.layer.matrix.parts=[self.shared]
        cache.register(4,identity(self.path),self.cache,self.cfg,self.dev,self.layer)
        self.assertEqual(cache.used,12)
