"""Batch decoding keeps full per-shot metadata and only one codec live at a time."""
import gc
import unittest
import weakref
from unittest.mock import patch
from pathlib import Path
import torch
from backend import media, ear_vae, turbo_vaed


class Video:
    first = step = 1
    def windows(self, latent):
        yield torch.full((3, 1, 16, 16), float(latent[0, 0, 0, 0, 0]))


class Audio:
    def __call__(self, z, interrupt):
        interrupt()
        return z[:, :1, :1].expand(1, 2, 5000).contiguous()


def jobs():
    return [((torch.full((48, 1, 1, 1), float(i)), torch.full((5, 64), float(i)), f, str(i)),
             Path('video'), Path('audio'), 512) for i, f in enumerate((12.5, 25, 12.5))]


class SharedDecode(unittest.TestCase):
    def test_order_release_and_crop(self):
        live = []
        def make(cls):
            def load(*args):
                self.assertFalse(any(ref() is not None for ref in live))
                codec = cls()
                live.append(weakref.ref(codec))
                return codec
            return load
        def stats(name):
            return dict(mean=torch.full((64,), float(name)+1), std=torch.ones(64))
        calls = []
        with patch.object(turbo_vaed, 'load_decoder', new=make(Video)), \
             patch.object(ear_vae, 'load_decoder', new=make(Audio)), \
             patch.object(ear_vae, 'load_file', new=stats):
            frames,audio,rates = media.decode_many(jobs(), 'cpu', progress=lambda n,t:calls.append((n,t)))
        gc.collect()
        self.assertEqual([ref() for ref in live], [None,None])
        self.assertEqual([len(x) for x in frames], [1,2,1])
        self.assertEqual([float(x[0,0,0,0]) for x in frames], [.5,1.,1.])
        self.assertEqual([float(a['waveform'][0,0,0]) for a in audio], [1.,3.,5.])
        self.assertEqual([a['waveform'].shape for a in audio], [(1,2,3528)]*3)
        self.assertEqual(rates,[12.5,25,12.5])
        self.assertEqual(calls,sorted(calls))
        self.assertEqual(calls[-1][0],calls[-1][1])

    def test_no_audio_on_cancel(self):
        with patch.object(turbo_vaed, 'load_decoder', return_value=Video()), \
             patch.object(ear_vae, 'load_decoder') as load:
            with self.assertRaises(InterruptedError):
                media.decode_many(jobs(), 'cpu', interrupt=lambda: (_ for _ in ()).throw(InterruptedError()))
        load.assert_not_called()
        self.assertEqual(media.decode_many([], 'cpu'), ([],[],[]))
