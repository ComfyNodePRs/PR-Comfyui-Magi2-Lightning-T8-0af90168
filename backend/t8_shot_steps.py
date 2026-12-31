"""Independent Euler grids sharing one streamed model scan per round.

A shot completes after its own last interval. Remaining shots keep their own
state, conditioning, rotary coordinates and both sigma grids. Comparisons
at different step counts can share the initial evaluation. At equal counts
the grouped dispatcher can also share identical subsequent inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
import re

import torch

from .t8_sequence import ClipGroup, Shots


def counts(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请填写步数，用逗号或空格分隔。")
    parts = re.split(r"\s*[,，]\s*|\s+", value.strip())
    if not 2 <= len(parts) <= 12 or not all(re.fullmatch(r"[0-9]{1,2}", x) for x in parts):
        raise ValueError("请填写 2–12 个整数，例如 8, 16, 25。")
    result = tuple(map(int, parts))
    if min(result) < 1 or max(result) > 25:
        raise ValueError("分镜独立步数支持每条 1–25 步。")
    return result


def dimensions(value, count, width, height):
    """Optional per-prompt spatial overrides. A dash uses the common size."""
    if not isinstance(value,str):
        raise ValueError("请使用 512x288, 256x144 或留空。")
    if not value.strip():
        return ((width,height),)*count
    fields = re.split(r"[,，]",value)
    if len(fields)!=count:
        raise ValueError(f"每条提示对应一个尺寸，共需 {count} 个，用逗号分隔。用 - 沿用默认宽高。")
    result=[]
    for field in fields:
        if field.strip() == "-":
            result.append((width,height))
            continue
        match=re.fullmatch(r"\s*([0-9]{2,4})\s*[xX×]\s*([0-9]{2,4})\s*",field)
        if not match or not all(32<=int(x)<=2048 and int(x)%16==0 for x in match.groups()):
            raise ValueError("分镜尺寸请填写宽x高，例如 512x288。宽高须为 32–2048 之间的 16 的倍数。")
        result.append(tuple(map(int,match.groups())))
    return tuple(result)


@dataclass(frozen=True)
class StepPlan:
    steps: tuple[int, ...]
    sources: tuple[int, ...]
    delays: tuple[int, ...] = ()
    sizes: tuple[tuple[int,int], ...] = ()
    selected: tuple[int, ...] = ()
    modes: tuple[str, ...] = ()
    grouped: tuple = ()
    assigned: tuple = ()

    def profiles(self, value, layout):
        """One option per step column, before expanding or filtering outputs."""
        from .t8_time import MODES
        if not isinstance(value,str):
            raise ValueError("请按步数顺序填写时间策略。")
        if not value.strip():
            return self
        names = tuple(re.split(r"\s*[,，]\s*|\s+",value.strip()))
        if not all(name=="full" or name in MODES for name in names):
            raise ValueError("时间策略支持 full、"+ "、".join(MODES)+"。")
        repeats = len(set(self.sources)) if layout=="compare" else 1
        columns = len(self.steps)//repeats
        if len(names) not in (1,columns):
            raise ValueError(f"请填一种全局时间策略，或按步数顺序填 {columns} 项。")
        modes = names * (len(self.steps)//len(names))
        return replace(self,modes=() if set(modes)=={"full"} else modes,grouped=(),delays=())

    def select(self, shots, value, width, height):
        """Choose 1-based output slots after expanding seed pairs and sizes.

        Retain original prompt indices even if the first selected shot is
        not the first prompt. Recompute dispatch for just the selected rows.
        """
        if not isinstance(value,str):
            raise ValueError("请填写要重跑的成片编号，留空运行全部。")
        if not value.strip():
            return self,shots,width,height
        fields=re.split(r"\s*[,，]\s*|\s+",value.strip())
        if len(fields)>len(self.steps) or not all(re.fullmatch(r"[0-9]{1,2}",x) for x in fields):
            raise ValueError("请用逗号分隔成片编号，例如 2, 5, 8。")
        slots=tuple(map(int,fields))
        if len(set(slots))!=len(slots) or not 1<=min(slots)<=max(slots)<=len(self.steps):
            raise ValueError(f"成片编号不能重复，每项范围为 1–{len(self.steps)}。")
        if self.selected or len(shots.items)!=len(self.steps):
            raise ValueError("分镜选择与原始时间表不匹配。")
        def pick(items):return tuple(items[i-1]for i in slots)
        sizes=pick(self.sizes) if self.sizes else ()
        if sizes and len(set(sizes))==1:
            width,height=sizes[0]
            sizes=()
        modes=pick(self.modes) if self.modes else ()
        sub=StepPlan(pick(self.steps),pick(self.sources),sizes=sizes,selected=slots,
                     modes=() if set(modes)=={"full"} else modes,
                     assigned=pick(self.assigned) if self.assigned else ())
        return sub,shots.pick(i-1 for i in slots),width,height

    def spatial(self, value, width, height):
        sizes=dimensions(value,len(set(self.sources)),width,height)
        if len(set(sizes))==1:
            return replace(self, sizes=()), *sizes[0]
        return replace(self, sizes=tuple(sizes[j] for j in self.sources)), width, height

    def lengths(self, shots, t, a, width, height):
        if not self.sizes:
            return shots.tokens(t*(height//16)*(width//16)+a)
        return [base+t*(h//16)*(w//16)
                for base,(w,h) in zip(shots.tokens(a),self.sizes,strict=True)]

    @classmethod
    def build(cls, shots, step_counts, layout, *, shot_profiles=""):
        if not isinstance(shots, Shots) or not 1 <= len(shots.items) <= 12:
            raise ValueError("请连接独立分镜或多行提示词。")
        values = counts(step_counts)
        n = len(shots.items)
        if layout == "per_shot":
            if n != len(values):
                raise ValueError(f"有 {n} 个分镜，收到了 {len(values)} 个步数。请给每个分镜填一个步数。")
            return cls(values, tuple(range(n)), assigned=shots.assigned).profiles(shot_profiles,layout), shots
        if layout != "compare":
            raise ValueError("请选择 per_shot 或 compare。")
        if n * len(values) > 12:
            raise ValueError("同种子对照的分镜数乘以步数档位数不能超过 12。")
        sources = tuple(j for j in range(n) for _ in values)
        expanded = shots.pick(sources)
        result = cls(values * n, sources, assigned=expanded.assigned).profiles(shot_profiles,layout)
        if len(set(values)) != len(values):
            from . import t8_time
            seen = set()
            for j,k in enumerate(values):
                mode = result.modes[j] if result.modes else "full"
                # Short grids can fall back to ordinary Euler, even if the
                # selected profile usually predicts several clock inputs.
                if max(t8_time.plan(mode,k,1)) == 1:
                    mode = "full"
                if (k,mode) in seen:
                    raise ValueError("同种子同一步数对照需要不同的有效时间策略，例如 16, 16 搭配 full, time_fidelity。")
                seen.add((k,mode))
        return result, expanded

    def validate(self, shots, steps, variants):
        if self.modes or self.grouped:
            from .t8_shot_groups import validate
            validate(self)
        if (not isinstance(shots, Shots) or len(shots.items) != variants or
                len(self.steps) != variants or len(self.sources) != variants or self.assigned != shots.assigned or
                any(type(v) is not int or not 1 <= v <= 25 for v in self.steps) or
                any(type(v) is not int or not 0 <= v < (12 if self.selected else variants) for v in self.sources) or
                max(self.steps) != steps):
            raise ValueError("分镜时间表与当前分镜不匹配。")
        if self.selected and (len(self.selected)!=variants or len(set(self.selected))!=variants or
                any(type(i)is not int or not 1<=i<=12 for i in self.selected)):
            raise ValueError("所选成片编号与分镜时间表不匹配。")
        if self.delays and (len(self.delays) != variants or any(
                type(d) is not int or d < 0 or d+n > steps for d,n in zip(self.delays,self.steps))):
            raise ValueError("分镜延迟超过完整时间表。")
        if self.sizes and (len(self.sizes)!=variants or any(
                not isinstance(pair,tuple) or len(pair)!=2 or
                any(type(x)is not int or not 32<=x<=2048 or x%16 for x in pair) for pair in self.sizes)):
            raise ValueError("分镜尺寸与分镜数量不匹配。")
        first = {}
        for j, source in enumerate(self.sources):
            origin = first.setdefault(source, j)
            if self.assigned and self.assigned[j] != self.assigned[origin]:
                raise ValueError("同一个分镜的多档对照必须使用相同种子。")
            if self.sizes and self.sizes[j]!=self.sizes[origin]:
                raise ValueError("同种子对照的不同档位必须共用该镜的尺寸。")
            if any(x is not y for x, y in zip(shots.items[j], shots.items[origin])):
                raise ValueError("同种子步数对照必须共用同一份提示和参考素材。")

    def seeds(self, seed):
        from .t8_sequence import seeds_for
        return seeds_for(seed, self.sources, self.assigned)

    @property
    def shared(self):
        return len(self.sources) > len(set(self.sources))

    def dispatch(self, tokens, attention, *, opening=0):
        if self.modes:
            from .t8_shot_groups import allocate
            return allocate(self,tokens,attention,opening=opening)
        # Sol and Sage AV protect the first two evaluations. Without local
        # per-shot flags these backends must keep all starts synchronized.
        if opening or len(self.steps)==1 or attention != "dense" or os.getenv("MAGI2_T8_STAGGER_SHOTS", "1") == "0":
            return replace(self, delays=())
        from .t8_dispatch import offsets
        return replace(self, delays=offsets(self.steps, tokens, self.shared))

    def peak(self, tokens):
        if self.grouped:
            from .t8_shot_groups import peak
            return peak(self,tokens)
        work = [self.schedule(i)[1] for i in range(max(self.steps))]
        return max(sum(tokens[j] for j in row) for row in work), max(map(len, work))

    def local(self, i, j):
        if not i and self.shared:
            return 0
        return i - (self.delays[j] if self.delays else 0)

    def schedule(self, i):
        # Keep output order even for unsorted grids such as 16, 8, 25.
        if i or not self.shared:
            active = tuple(j for j, n in enumerate(self.steps) if int(self.shared) <= self.local(i,j) < n)
            return active, active, tuple(range(len(active)))
        active = tuple(range(len(self.steps)))
        slots = {}
        indices = []
        for j, source in enumerate(self.sources):
            if source not in slots:
                slots[source] = len(indices)
                indices.append(j)
        return active, tuple(indices), tuple(slots[s] for s in self.sources)

    def report(self):
        if self.grouped:
            from .t8_shot_groups import report
            return report(self)
        work = [self.schedule(i) for i in range(max(self.steps))]
        info = dict(shot_steps=list(self.steps), shot_sources=list(self.sources),
                    shot_delays=list(self.delays or (0,)*len(self.steps)),
                    shot_evaluations=[[self.local(i,j)+1 if j in a else None for j in range(len(self.steps))]
                                      for i,(a,_,_) in enumerate(work)],
                    shots_active=[len(a) for a, _, _ in work],
                    shots_computed=[len(b) for _, b, _ in work],
                    shot_intervals=sum(self.steps), shared_first=len(self.steps)-len(set(self.sources)))
        if self.sizes:
            info["shot_sizes"]=[list(pair)for pair in self.sizes]
        if self.selected:
            info["selected_outputs"]=list(self.selected)
        return info


class ShotEuler:
    def __init__(self, plan, seq, shift, audio_shift):
        self.plan = plan
        self.all = seq
        self.current = None
        self.indices = None
        self.grids = {}
        self.next_index = 0
        if plan.sizes:
            self.splits = [48*s.V for s in seq.clips]
        for n in set(plan.steps):
            t = torch.linspace(1., 0., n+1, device="cpu")
            self.grids[n] = torch.stack([k*t/(1+(k-1)*t) for k in (shift, audio_shift)], 1)

    def unpack(self, video):
        if not self.plan.sizes:
            return video
        return tuple(v.view(48,*seq.grid) for v,seq in zip(video.split(self.splits),self.all.clips,strict=True))

    def advance(self, i, model, video, audio, first_frame):
        if i != self.next_index or i >= max(self.plan.steps):
            raise ValueError("分镜轮次不连续。")
        active, work, slots = self.plan.schedule(i)
        if self.indices != work:
            self.indices = work
            if len(work)==len(self.all.clips):
                self.current=self.all
            else:
                options={"spatial":True} if self.plan.sizes else {}
                self.current=ClipGroup((self.all.clips[j] for j in work),**options)
            model.bind_sequence(self.current, len(work))
            self.rows = (None if len(work) == len(audio) else
                         torch.tensor(work, dtype=torch.long, device=video.device))
        video = self.unpack(video)
        clocks = torch.stack([self.grids[self.plan.steps[j]][self.plan.local(i,j)] for j in work])
        if first_frame is not None:
            video[:, :, :1].copy_(first_frame)
        a = audio if self.rows is None else audio.index_select(0,self.rows)
        if self.plan.sizes:
            v,u = self.current.forward_spatial(model,[video[j]for j in work],a,clocks)
        else:
            x = video if self.rows is None else video.index_select(0, self.rows)
            vt = clocks[:, :1].expand(-1, video.size(2))
            if first_frame is not None:
                vt = vt.clone()
                vt[:, 0] = 0
            v, u = self.current.forward_many(model, x, vt, a, clocks[:, 1])
        for j, slot in zip(active, slots):
            t = self.grids[self.plan.steps[j]]
            k = self.plan.local(i,j)
            delta = t[k] - t[k+1]
            video[j].sub_(v[slot]*float(delta[0]))
            audio[j].sub_(u[slot]*float(delta[1]))
        if first_frame is not None:
            video[:, :, :1].copy_(first_frame)
        self.next_index += 1
        return len(active), len(work)
