"""Measure two local MAGI-2 exports with equal frame grids. CPU only."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def _ssim(x, y):
    """Pool 11x11 windows per RGB channel with no artificial border."""
    if min(x.shape[-2:]) < 11:
        raise ValueError("Frames must be at least 11 x 11")
    mx, my, x2, y2, xy = F.avg_pool2d(torch.cat([x, y, x*x, y*y, x*y]), 11, stride=1).chunk(5)
    a = (2 * mx * my + 0.0001) * (2 * (xy - mx * my) + 0.0009)
    b = (mx.square() + my.square() + 0.0001) * (x2 - mx.square() + y2 - my.square() + 0.0009)
    return float((a / b).mean())


def _corr(x, y):
    u, v = x.double().flatten(), y.double().flatten()
    u, v = u - u.mean(), v - v.mean()
    norm = u.norm() * v.norm()
    if norm < 1e-10:
        return None
    return float((torch.dot(u, v) / norm).clamp(-1, 1))


def _audio(path, seconds):
    import av
    with av.open(str(path)) as reader:
        if len(reader.streams.audio) != 1:
            raise ValueError("Expected one stereo audio stream")
        stream = reader.streams.audio[0]
        rate = stream.rate
        if rate != 44100 or stream.channels != 2:
            raise ValueError("Expected stereo MAGI-2 export at 44.1 kHz")
        chunks = [torch.from_numpy(frame.to_ndarray()).float() for frame in reader.decode(audio=0)]
        if not chunks:
            raise ValueError("No audio decoded")
    x = torch.cat(chunks, dim=-1)
    samples = round(seconds * rate)
    if x.shape[0] != 2 or abs(x.shape[-1]-samples) > 2048 or not torch.isfinite(x).all():
        raise ValueError("Audio format, values or duration do not match MAGI-2 export")
    return x[:, :samples]


def _sound_stats(a, b):
    def spectrum(x):
        z = torch.stft(x, 2048, hop_length=440, window=torch.hann_window(2048), return_complex=True)
        return torch.log1p(z.abs().mean(0)*30)
    def envelope(x):
        return x.unfold(-1, 1102, 440).square().mean((0, -1)).sqrt()
    def level(x):
        return 10 * math.log10(max(float(x.square().mean()), 1.e-15))
    if a.shape != b.shape or a.shape[-1] < 2048:
        raise ValueError("Exported audio lengths differ or are too short")
    return {"spectrum_corr": _corr(spectrum(a), spectrum(b)),
            "envelope_corr": _corr(envelope(a), envelope(b)), "sample_corr": _corr(a, b),
            "rms_dbfs": [level(a), level(b)]}


def _rgb(frame):
    x = frame.to_ndarray(format="rgb24")
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.


def _single(reader):
    if len(reader.streams.video) != 1:
        raise ValueError("Expected a single video stream")
    s = reader.streams.video[0]
    if not s.average_rate or s.average_rate <= 0:
        raise ValueError("Missing frame rate")
    return s.width, s.height, s.average_rate


@torch.inference_mode()
def compare(reference, candidate):
    import av
    paths = [Path(reference).resolve(strict=True), Path(candidate).resolve(strict=True)]
    err, ssim = [], []
    previous = None
    energy = torch.zeros(2, dtype=torch.float64)
    repeats = [0, 0]
    with ExitStack() as stack:
        readers = [stack.enter_context(av.open(str(p))) for p in paths]
        width, height, fps = _single(readers[0])
        if _single(readers[1]) != (width, height, fps):
            raise ValueError("Resolution or frame rate mismatch")
        for i, pair in enumerate(zip_longest(*(r.decode(video=0) for r in readers))):
            if any(f is None for f in pair):
                raise ValueError("Frame counts differ")
            if i == 0:
                starts = [f.time for f in pair]
            if any(f.time is None or start is None or abs(f.time-start-i/float(fps)) > .001
                   for f, start in zip(pair, starts)):
                raise ValueError("Unexpected frame times")
            x, y = map(_rgb, pair)
            if x.shape != (3, height, width) or y.shape != x.shape:
                raise ValueError("Frame dimensions changed")
            err.append(float((x-y).square().mean()))
            ssim.append(_ssim(x, y))
            if previous is not None:
                for m, z in enumerate((x, y)):
                    change = float((z-previous[m]).square().mean())
                    repeats[m] += int(change == 0.)
                    energy[m] += change
            previous = x, y
    if len(err) < 2:
        raise ValueError("At least two video frames required")
    mse = sum(err)/len(err)
    audio = _sound_stats(*(_audio(p, len(err)/float(fps)) for p in paths))
    return {"files": [p.name for p in paths], "width": width, "height": height, "fps": float(fps),
            "frames": len(err), "motion_rms": (energy/(len(err)-1)).sqrt().tolist(),
            "identical_adjacent_pairs": repeats, "mean_rgb_ssim": sum(ssim)/len(ssim),
            "min_ssim_frame": ssim.index(min(ssim)), "min_ssim": min(ssim),
            "rgb_psnr_db": None if mse == 0 else -10.*math.log10(mse), "audio": audio}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    data = compare(args.reference, args.candidate)
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    print(raw)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(raw + "\n")


if __name__ == "__main__":
    main()
