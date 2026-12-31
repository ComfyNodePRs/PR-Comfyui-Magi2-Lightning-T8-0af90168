import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.nn import functional as F
from backend import t8_advanced as adv, t8_refine as refine
from backend.vae2_2 import VideoEncoder


class Pair:
    is_nested = True
    def __init__(self, items):
        self.items = items

    def unbind(self):
        return tuple(self.items)


class RefineTests(unittest.TestCase):
    def setUp(self):
        key = "comfy.nested_tensor"
        if key in sys.modules:
            self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
        else:
            self.addCleanup(sys.modules.pop, key, None)
        sys.modules[key] = SimpleNamespace(NestedTensor=Pair)
        self.target = adv.Layout(64,48,.40,12.5)
        self.grid = torch.linspace(1.,0.,9)
        self.frames = torch.rand(5,32,48,3)
        self.samples = (torch.zeros(48,2,2,3),torch.randn(18,64),12.5,"stats")

    def prep(self, **kwargs):
        settings = dict(samples=self.samples, images=self.frames, target=self.target.empty(),
                        sigmas=self.grid, tail_steps=2)
        return refine.prepare(**{**settings, **kwargs})

    @torch.inference_mode()
    def test_streamed_resize_and_encode(self):
        model = VideoEncoder(dim=8).eval()
        for images in (self.frames, torch.rand(5,48,64,3)):
            before = images.clone()
            prep = self.prep(images=images)
            actual, tail = refine.encode(prep, model, None)
            self.assertEqual(adv.layout_of(actual), self.target)
            packed, audio = self.target.parts(actual["samples"])
            # Independently construct the exact full clip as the old encoder sees it.
            ref = F.interpolate(images.permute(0,3,1,2),size=(48,64),
                                mode='bilinear',align_corners=False)
            ref = (ref * 2 - 1).transpose(0,1).unsqueeze(0)
            torch.testing.assert_close(packed, model(ref), atol=0., rtol=0.)
            self.assertTrue(torch.equal(images, before))
            self.assertTrue(torch.equal(audio[0].T, self.samples[1]))
            self.assertTrue(torch.equal(tail, self.grid[6:]))
            self.assertNotEqual(audio.data_ptr(), self.samples[1].data_ptr())

    def test_interpolated_25fps(self):
        target = adv.Layout(64,48,.40,25.)
        rgb = torch.rand(10,32,48,3)
        for n in (9,10):
            ready = self.prep(target=target.empty(),images=rgb[:n])
            chunks = list(refine.windows(ready[1], target, None))
            self.assertEqual([x.shape[2] for x in chunks],[1,4,4])
            self.assertTrue(torch.equal(ready[1], rgb[:-1]))
        with self.assertRaises(ValueError):
            self.prep(target=target.empty())
        h = torch.zeros(48,3,2,3)
        ready = self.prep(samples=(h,self.samples[1],25.,"stats"),target=target.empty(),images=rgb)
        self.assertTrue(torch.equal(ready[1],rgb[:-1]))

    def test_invalid_before_encode(self):
        bad = torch.zeros_like(self.samples[1]).fill_(float('nan'))
        for args in ({"samples":(self.samples[0],bad,12.5,None)},
                     {"samples":(self.samples[0],bad.T,12.5,None)},
                     {"samples":(self.samples[0],self.samples[1],25.,None)},
                     {"target":adv.Layout(64,48,.8,12.5).empty()},
                     {"images":self.frames[:4]}, {"images":self.frames.byte()},
                     {"images":self.frames[...,:1]}, {"tail_steps":0},{"tail_steps":True},
                     {"tail_steps":8},{"sigmas":self.grid.flip(0)}):
            with self.subTest(fields=list(args)), self.assertRaises(ValueError):
                self.prep(**args)

    def test_breaks_before_next_group(self):
        prep = self.prep()
        interrupt = Mock(side_effect=[None,InterruptedError()])
        chunks = refine.windows(prep[1],prep[0],interrupt)
        self.assertEqual(next(chunks).shape,(1,3,1,48,64))
        with self.assertRaises(InterruptedError):
            next(chunks)
        rgb = self.frames.clone()
        rgb[-1] = float("inf")
        with self.assertRaises(ValueError):
            list(refine.windows(rgb,self.target,None))

    @torch.inference_mode()
    def test_window_contract(self):
        model = VideoEncoder(dim=8).eval()
        for frames in ([],[torch.rand(1,3,2,32,32)],
                       [torch.rand(1,3,1,32,32),torch.rand(1,3,4,64,64)]):
            with self.assertRaises(ValueError):
                model.encode_windows(frames)
