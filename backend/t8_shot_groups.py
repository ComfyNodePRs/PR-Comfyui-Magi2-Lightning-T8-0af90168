"""Independent grouped Euler grids for T8's per-shot and paired sampler.

Each clip owns both time grids, the two most recent velocity pairs and the
optional endpoint integral. A pass can evaluate several clocks of one shot
alongside a single clock of another. Comparisons share only identical inputs
before the first differing forecast. Never regroup the solver after a lookup.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import os
import torch

from . import t8_time
from .t8_sequence import ClipGroup
from .t8_shot_steps import ShotEuler


def widths(plan):
    # Make this choice independently of batch composition. Reordering a
    # selection or replaying a single cache miss must retain the same solver.
    return tuple(t8_time.plan(m,n,1) for m,n in zip(plan.modes,plan.steps,strict=True))


def validate(plan):
    if (not len(plan.steps)==len(plan.modes) or plan.delays
            or not all(m=="full" or m in t8_time.MODES for m in plan.modes)):
        raise ValueError("分镜时间策略和步数不匹配。")
    if not plan.grouped:
        return
    jobs = widths(plan)
    if (len(plan.grouped)!=max(map(len,jobs)) or
            any(len(row)!=len(jobs) or not any(row) for row in plan.grouped)):
        raise ValueError("分组时间表有遗漏。")
    for j,counts in enumerate(jobs):
        seq = tuple(row[j] for row in plan.grouped if row[j])
        expected = tuple((sum(counts[:i]),count)for i,count in enumerate(counts))
        if seq!=expected or (plan.shared and plan.grouped[0][j]!=(0,1)):
            raise ValueError("分组时间表未按原顺序覆盖全部时刻。")


def _place(load, demand):
    """Choose ordered slots that minimize peak token count, then smaller peaks."""
    # Vectors are sorted by load so a locally better suffix is still better
    # after adding a fixed prefix. At most 26 x 26 states for a 25-step grid.
    @lru_cache(maxsize=None)
    def solve(i,j):
        if j==len(demand):
            return tuple(sorted(load[i:],reverse=True)), ()
        tail,slots = solve(i+1,j+1)
        best = tuple(sorted((*tail,load[i]+demand[j]),reverse=True)), (i,*slots)
        if len(load)-i>len(demand)-j:
            tail,slots = solve(i+1,j)
            best = min(best,(tuple(sorted((*tail,load[i]),reverse=True)),slots))
        return best
    choice = solve(0,0)[1]
    solve.cache_clear()
    return choice


def _common_prefix(plan,jobs):
    """Reserve matching sequential steps and the anchor of the first forecast.

    For a 16 / 16 full and fidelity pair, both paths have performed eight
    unmodified Euler updates at the start of call nine. Call nine is shared.
    From there on we treat the two paths as independent, even if their
    clocks later coincide. Different step counts share only the first call.
    """
    locked = [int(plan.shared)]*len(jobs)
    if not plan.shared:
        return locked
    families = {}
    for j,pair in enumerate(zip(plan.sources,plan.steps,strict=True)):
        families.setdefault(pair,[]).append(j)
    for members in families.values():
        if len(members)<2:
            continue
        # A singleton can consume the first output of a longer group. Two
        # longer groups also need identical secant parameters for their
        # overlapping proposals. Never pool unlike extrapolators.
        if len({t8_time.MODES[plan.modes[j]][1] for j in members
                if max(jobs[j])>1})>1:
            continue
        anchors = {j:next((i+1 for i,n in enumerate(jobs[j]) if n>1),len(jobs[j]))
                   for j in members}
        second = sorted(anchors.values())[-2]
        for j,depth in anchors.items():
            locked[j] = min(depth,second)
    return locked


def allocate(plan,tokens,attention,*,opening=0):
    validate(plan)
    if len(tokens)!=len(plan.steps) or not all(type(t) is int and t>0 for t in tokens):
        raise ValueError("缺少分镜的实际位置数。")
    jobs = widths(plan)
    if all(max(job)==1 for job in jobs):
        return replace(plan,modes=(),grouped=()).dispatch(tokens,attention,opening=opening)
    stagger = attention=="dense" and os.getenv("MAGI2_T8_STAGGER_SHOTS","1")!="0"
    horizon = max(map(len,jobs))
    grid = [[None]*len(jobs) for _ in range(horizon)]
    # First give the longest trajectories their mandatory slots. Place
    # shorter trajectories in gaps, without extending the number of reads.
    order = sorted(range(len(jobs)),key=lambda j:(-len(jobs[j]),-tokens[j],j))
    load = [0]*horizon
    locked = _common_prefix(plan,jobs)
    # Align the precision switch without changing which inputs may be shared.
    pinned = [max(k,min(opening,len(row))) for k,row in zip(locked,jobs,strict=True)]
    for j,depth in enumerate(pinned):
        start = 0
        for i in range(depth):
            grid[i][j] = (start,jobs[j][i])
            start += jobs[j][i]
    for i in range(max(pinned)):
        members = _blocks(plan,i,grid,locked)
        load[i] = sum(tokens[js[0]] * grid[i][js[0]][1] for js in members)
    for j in order:
        depth = pinned[j]
        counts = jobs[j][depth:]
        demand = [n*tokens[j] for n in counts]
        slots = _place(load[depth:],demand) if stagger else range(len(counts))
        start = sum(jobs[j][:depth])
        for i,n,work in zip(slots,counts,demand,strict=True):
            grid[i+depth][j] = start,n
            load[i+depth] += work
            start += n
    out = replace(plan,grouped=tuple(map(tuple,grid)))
    validate(out)
    return out


def _blocks(plan,i,grid,locked):
    batches = {}
    for j,item in enumerate(grid[i]):
        if item is None:
            continue
        if i==0 and plan.shared:
            key = (plan.sources[j],)
        elif i<locked[j] and item[0]==i and all(grid[q][j]==(q,1) for q in range(i)):
            key = (plan.sources[j],plan.steps[j])
        else:
            key = j
        batches.setdefault(key,[]).append(j)
    # Evaluate the longest prefix once. Its anchor (and possibly a shorter
    # prefix of proposals) is also the input of every smaller group.
    return [sorted(js,key=lambda j:-grid[i][j][1]) if len(js)>1 else js
            for js in batches.values()]


def work(plan,i):
    """Return owners of the model rows and slices into the result per shot."""
    indices,active = [],{}
    locked = _common_prefix(plan,widths(plan)) if plan.shared else (0,)*len(plan.steps)
    for js in _blocks(plan,i,plan.grouped,locked):
        owner = js[0]
        start = len(indices)
        indices.extend([owner]*plan.grouped[i][owner][1])
        for j in js:
            active[j] = (start,start+plan.grouped[i][j][1])
    return tuple(indices),active


def peak(plan,tokens):
    rows = [work(plan,i)[0] for i in range(len(plan.grouped))]
    return max(sum(tokens[j]for j in row)for row in rows),max(map(len,rows))


def report(plan):
    rows = [work(plan,i)for i in range(len(plan.grouped))]
    jobs = widths(plan)
    info = dict(shot_steps=list(plan.steps),shot_sources=list(plan.sources),
                shot_profiles=list(plan.modes),shot_groups=[list(counts)for counts in jobs],
                shot_forecasts=[sum(g-1 for g in counts)for counts in jobs],
                shot_clocks=[[[x+1 for x in range(t[0],sum(t))] if t else [] for t in row]
                             for row in plan.grouped],
                shots_active=[len(active)for _,active in rows],
                shots_computed=[len(idx)for idx,_ in rows],
                shot_intervals=sum(plan.steps),shared_first=len(plan.steps)-len(set(plan.sources)))
    extra = sum(plan.steps)-sum(info["shots_computed"])-info["shared_first"]
    if extra:
        info.update(shared_after_first=extra,shot_unique_calls=sum(info["shots_computed"]))
    if plan.sizes:
        info["shot_sizes"] = [list(pair)for pair in plan.sizes]
    if plan.selected:
        info["selected_outputs"] = list(plan.selected)
    return info


class GroupedEuler(ShotEuler):
    def __init__(self,plan,seq,shift,audio_shift):
        super().__init__(plan,seq,shift,audio_shift)
        self.history = [[] for _ in plan.steps]
        self.endpoints = {}
        self.jobs = widths(plan)

    def advance(self,i,model,video,audio,first_frame):
        if i!=self.next_index or i>=len(self.plan.grouped):
            raise ValueError("分组采样轮次不连续。")
        owners,active = work(self.plan,i)
        if owners!=self.indices:
            self.indices = owners
            self.current = ClipGroup((self.all.clips[j] for j in owners),spatial=bool(self.plan.sizes))
            model.bind_sequence(self.current,len(owners))
        video = self.unpack(video)
        calls = []
        inputs = {}
        for j,(lo,hi) in active.items():
            n,mode = self.plan.steps[j],self.plan.modes[j]
            k,count = self.plan.grouped[i][j]
            state = video[j].unsqueeze(0),audio[j:j+1]
            clocks = self.grids[n]
            times = clocks[:,0],clocks[:,1]
            if not k and mode!="time_feedback" and max(self.jobs[j])>1:
                self.endpoints[j] = t8_time.Quadrature(mode,state,first_frame)
            if mode=="full":
                secant = correction = (0.,0.)
            else:
                _,secant,correction = t8_time.MODES[mode]
            points = t8_time.propose(state,times,k,count,self.history[j],first_frame,secant)
            if lo==len(calls):
                calls.extend((x[0],a[0],clocks[k+q]) for q,(x,a) in enumerate(points))
            inputs[j] = state,times,k,points,correction,mode
        if len(calls)!=len(owners):
            raise RuntimeError("分镜采样批次与时间表不一致。")
        videos,audios,clock = zip(*calls)
        c = torch.stack(clock)
        if self.plan.sizes:
            v,u = self.current.forward_spatial(model,videos,torch.stack(audios),c)
        else:
            vt = c[:,:1].expand(-1,video.size(2))
            if first_frame is not None:
                vt = vt.clone()
                vt[:,0] = 0
            v,u = self.current.forward_many(model,torch.stack(videos),vt,torch.stack(audios),c[:,1])
        for j,(lo,hi) in active.items():
            state,times,k,points,correction,mode = inputs[j]
            endpoint = self.endpoints.get(j)
            result = (torch.stack(v[lo:hi]) if self.plan.sizes else v[lo:hi],u[lo:hi])
            if mode=="full":
                # Exactly the same Euler rule as the ungrouped shot stepper.
                for x,y,t in zip(state,result,times,strict=True):
                    x.sub_(y*float(t[k]-t[k+1]))
                if first_frame is not None:
                    state[0][:,:,:1].copy_(first_frame)
            else:
                t8_time.accept(state,result,points,times,k,self.history[j],first_frame,
                               correction,endpoint,mode=="time_feedback")
            if k+len(points)==self.plan.steps[j]:
                self.history[j].clear()
                if endpoint is not None:
                    for x,target in zip(state,endpoint.state,strict=True):
                        x.copy_(target)
                    del self.endpoints[j]
        self.next_index += 1
        return len(active),len(owners)
