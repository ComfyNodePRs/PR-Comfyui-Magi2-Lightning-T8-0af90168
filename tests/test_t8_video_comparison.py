"""Exercise exported video diagnostics without requiring ffmpeg or a GPU."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from tools.compare_video import compare, _ssim, _sound_stats


def video(frames=4, fps=12.5, delta=0., jump=0.):
    def frame(i):
        x = np.full((16, 24, 3), 18 + i*12 + int(delta), dtype=np.uint8)
        return SimpleNamespace(time=i/fps + jump*(i == 2), to_ndarray=lambda **kw: x)
    fi = np.arange(round(44100*frames/fps), dtype='float32')
    audio = np.tile(np.sin(fi/32)*.07, (2, 1))
    streams = SimpleNamespace(video=[SimpleNamespace(width=24, height=16, average_rate=fps)],
                              audio=[SimpleNamespace(rate=44100, channels=2)])
    def decode(**kw):
        if 'video' in kw:
            return (frame(i) for i in range(frames))
        return iter([SimpleNamespace(to_ndarray=lambda: audio)])
    return SimpleNamespace(streams=streams, decode=decode)


class Comparisons(unittest.TestCase):
    def run_files(self, **kw):
        base, candidate = Path(__file__).resolve(), Path(__file__).resolve().parent / "test_t8_sequence.py"
        fake = SimpleNamespace(open=lambda p: nullcontext(video(**(kw if p==str(candidate) else {}))))
        with patch.dict(sys.modules, av=fake):
            return compare(base, candidate)

    def test_same_grid(self):
        data = self.run_files()
        self.assertEqual(data["frames"], 4)
        self.assertIsNone(data["rgb_psnr_db"])
        self.assertAlmostEqual(data["mean_rgb_ssim"], 1., places=6)
        self.assertAlmostEqual(data["audio"]["spectrum_corr"], 1., places=6)
        self.assertGreater(data["motion_rms"][0], 0.)

    def test_shift(self):
        data = self.run_files(delta=5)
        self.assertLess(data["mean_rgb_ssim"], 1.)
        self.assertAlmostEqual(data["rgb_psnr_db"], 34.1514, places=3)

    def test_bad_grid(self):
        for kw in [dict(frames=3), dict(fps=25), dict(jump=.02)]:
            with self.subTest(**kw), self.assertRaises(ValueError):
                self.run_files(**kw)

    def test_silence_and_small_frame(self):
        z = torch.zeros(2, 3200)
        self.assertIsNone(_sound_stats(z, z)["spectrum_corr"])
        with self.assertRaises(ValueError):
            _sound_stats(z, z[:, :-1])
        with self.assertRaises(ValueError):
            _ssim(z[:, :1, None], z[:, :1, None])
