"""Concatenate independent clips with unequal text or reference lengths.

The transformer shares I/O, token-local projections and expert kernels.
Each clip keeps its original coordinate system, times and attention domain.
"""
from __future__ import annotations

from dataclasses import dataclass

import re
import torch


def parse_seeds(value, count):
    """A dash retains the default offset of the *original* input shot."""
    if not isinstance(value, str) or len(value) > 512 or not 1 <= count <= 12:
        raise ValueError("请连接 1–12 条分镜，种子列表最长 512 个字符。")
    if not value.strip():
        return ()
    fields = re.split(r"\s*[,，]\s*|\s+", value.strip())
    if len(fields) != count:
        raise ValueError(f"请给 {count} 个分镜各填一个种子，用逗号分开。保留默认种子时填 -。")
    if any(x != "-" and (not re.fullmatch(r"[0-9]{1,20}", x) or int(x) >= 1 << 64) for x in fields):
        raise ValueError("种子只能填写 0 到 18446744073709551615 的整数，或用 - 沿用采样器。")
    return tuple(None if k == "-" else int(k) for k in fields)


def seeds_for(base, sources, assigned=()):
    if (not isinstance(assigned, tuple) or (assigned and len(assigned) != len(sources))
            or any(x is not None and (type(x) is not int or not 0 <= x < 1 << 64) for x in assigned)):
        raise ValueError("分镜种子与生成顺序不匹配。")
    return [assigned[i] if assigned and assigned[i] is not None else (base+j) % (1 << 64)
            for i, j in enumerate(sources)]


@dataclass(frozen=True)
class Shots:
    """Ordered Qwen feature tensors, each paired with its own reference latents."""
    items: tuple = ()
    assigned: tuple = ()

    def __post_init__(self):
        if self.assigned or not isinstance(self.assigned, tuple):
            seeds_for(0, range(len(self.items)), self.assigned)

    def with_seeds(self, value):
        return Shots(self.items, parse_seeds(value, len(self.items)))

    def pick(self, indices):
        indices = tuple(indices)
        return Shots(tuple(self.items[j] for j in indices),
                     tuple(self.assigned[j] for j in indices) if self.assigned else ())

    def append(self, text, refs=None):
        if len(self.items) >= 12:
            raise ValueError("一组最多 12 个分镜。")
        if not isinstance(text, torch.Tensor) or text.ndim != 2 or text.shape[1] != 5120 or not len(text):
            raise ValueError("请为每个分镜连接独立的 MAGI-2 提示词编码。")
        if refs is not None:
            from .references import validate_reference_latents
            validate_reference_latents(refs)
        return Shots(self.items + ((text, refs),), self.assigned + (None,) if self.assigned else ())

    def tokens(self, generated):
        from .references import reference_token_count
        return [generated + len(feature) + reference_token_count(refs) for feature, refs in self.items]


class ClipGroup:
    def __init__(self, sequences, *, spatial=False):
        self.clips = tuple(sequences)
        if not self.clips:
            raise ValueError("At least one MAGI-2 sequence is required")
        self.pack_factor = len(self.clips)
        first = self.clips[0]
        self.device = first.device
        self.grid = first.grid
        self.spatial = spatial
        self.V, self.A = first.V, first.A
        self.total = self.valid = sum(s.total for s in self.clips)
        self.attention_regions = []
        pos = 0
        for s in self.clips:
            if (s.total != s.valid or self.device != s.device or s.A != self.A or s.valid < s.V+s.A
                    or (not spatial and (self.grid != s.grid or s.V != self.V))
                    or (spatial and (s.grid[0]!=self.grid[0] or s.V!=s.grid[0]*s.grid[1]*s.grid[2]))):
                raise ValueError("Packed MAGI-2 clips need matching devices, grids and audio lengths without padding")
            self.attention_regions.append((pos, s.total, s.V, getattr(s, "protected_prefix", 0)))
            pos += s.total
        self.text = torch.cat([s.text for s in self.clips])
        self.coords = torch.cat([s.coords for s in self.clips])
        self.modality = torch.cat([s.modality for s in self.clips])
        self.static_x = torch.cat([s.static_x for s in self.clips])

    def forward_spatial(self, model, videos, audios, clocks):
        """One diffusion time per clip, with no padding to the largest grid."""
        if (not self.spatial or tuple(clocks.shape)!=(self.pack_factor,2)
                or tuple(audios.shape)!=(self.pack_factor,self.A,64)):
            raise ValueError("Mixed spatial grids require independent clocks and matched audio rows")
        x = self.static_x.clone()
        times = clocks.to(device=self.device,dtype=torch.float32)
        features = []
        for j,(seq,region,video) in enumerate(zip(self.clips,self.attention_regions,videos,strict=True)):
            if tuple(video.shape)!=(48,*seq.grid):
                raise ValueError("MAGI-2 video grid and per-shot shape do not match")
            pos = region[0]
            x[pos:pos+seq.V,:48] = video.flatten(1).T
            x[pos+seq.V:pos+seq.V+seq.A] = audios[j]
            features.append(seq._time_features(1,times[j,0].expand(seq.grid[0]),times[j,1]))
        out = model(x, self.text, self.coords, self.modality, torch.cat(features), self.valid)
        v,u=[],[]
        for seq,(pos,_,size,_) in zip(self.clips,self.attention_regions,strict=True):
            v.append(out[pos:pos+size,:48].reshape(*seq.grid,48).movedim(-1,0))
            u.append(out[pos+size:pos+size+seq.A])
        return v,torch.stack(u)

    def forward_many(self, model, videos, video_t, audios, audio_t):
        if self.spatial:
            raise ValueError("Use separate spatial rows for mixed-resolution video")
        n, remainder = divmod(len(videos), self.pack_factor)
        if (not n or remainder or len(videos) != len(audios)
                or tuple(videos.shape[2:]) != tuple(self.grid) or audios.shape[1] != self.A):
            raise ValueError("Packed MAGI-2 clips do not match the latent batch")
        if n > 1 and getattr(model, "segment_rows", None) != self.total:
            raise ValueError("Bind the packed sequence before running multiple clocks")
        x = self.static_x.expand(n, -1, -1).clone()
        shared = video_t.ndim == 1
        at = torch.as_tensor(audio_t, device=self.device, dtype=torch.float32).reshape(-1)
        if not shared and (len(video_t) != len(videos) or at.numel() != len(videos)):
            raise ValueError("Clock batch does not match the packed clips")
        features = []
        for j, (seq, region) in enumerate(zip(self.clips, self.attention_regions)):
            pos = region[0]
            v, a = videos[j::self.pack_factor], audios[j::self.pack_factor]
            x[:, pos:pos+self.V, :v.shape[1]] = v.flatten(2).transpose(1, 2)
            x[:, pos+self.V:pos+self.V+self.A, :a.shape[-1]] = a
            if shared:
                clocks = seq._time_features(1, video_t, at).unsqueeze(0)
            else:
                vt, t = video_t[j::self.pack_factor], at[j::self.pack_factor]
                clocks = seq._time_features(n, vt, t).view(n, seq.total, -1)
            features.append(clocks)
        embedded = torch.cat(features, 1).flatten(0, 1)
        out = model(x.flatten(0, 1), self.text, self.coords, self.modality, embedded, self.valid)
        out = out.view(n, self.total, -1)
        parts = torch.stack([out[:, p:p+self.V+self.A] for p, *_ in self.attention_regions], 1).flatten(0, 1)
        v = parts[:, :self.V, :videos.shape[1]].reshape(len(videos), *self.grid, -1).movedim(-1, 1)
        return v, parts[:, self.V:]
