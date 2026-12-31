import unittest
from types import SimpleNamespace

import torch

from backend import sampler
from backend.data_proxy import Sequence, References
from backend.t8_sequence import ClipGroup


class Echo:
    def __init__(self, width):
        self.segment_rows = width

    def __call__(self, x, text, coords, modality, clock, valid):
        self.args = x, text, coords, modality, clock, valid
        if len(clock) != len(x):
            clock = clock.repeat(len(x)//len(clock), 1)
        return x + clock[:, :1]


class Heterogeneous(unittest.TestCase):
    def sequence(self, words, picture=False):
        cfg = sampler.config().evaluation_config.data_proxy_config
        refs = References(images=[torch.randn(48,1,3,5)] if picture else [])
        return Sequence(cfg, grid=(3,3,2), fps=12.5, stride=4, audio_len=7,
                        text=torch.randn(words,5120), refs=refs, device=torch.device("cpu"))

    def test_grouped_clocks_and_reference_rows(self):
        torch.manual_seed(408)
        items = [self.sequence(4), self.sequence(2, True), self.sequence(7)]
        group = ClipGroup(items)
        videos = torch.randn(6,48,3,3,2)
        audios = torch.randn(6,7,64)
        for shared in [True, False]:
            vt = torch.rand(3) if shared else torch.rand(6,3)
            at = .5 if shared else torch.rand(6)
            model = Echo(group.total)
            v,a = group.forward_many(model, videos, vt, audios, at)
            self.assertEqual(model.args[-1], sum(i.total for i in items))
            self.assertTrue(torch.equal(model.args[1], torch.cat([i.text for i in items])))
            rows = model.args[0].view(2,group.total,-1)
            for i in range(6):
                j = i % 3
                s = items[j]
                oracle = Echo(s.total)
                x,y = s.forward(oracle, videos[i], vt if shared else vt[i], audios[i], at if shared else at[i])
                self.assertTrue(torch.equal(x,v[i]))
                self.assertTrue(torch.equal(y,a[i]))
                start, count, video, prefix = group.attention_regions[j]
                self.assertEqual((count,video,prefix),(s.total,s.V,0))
                self.assertTrue(torch.equal(rows[i//3,start:start+count],oracle.args[0]))

    def test_incompatible_group_is_rejected(self):
        with self.assertRaises(ValueError):
            ClipGroup([])
        s = self.sequence(5)
        b = self.sequence(6)
        b.total += 1
        with self.assertRaises(ValueError):
            ClipGroup([s,b])
