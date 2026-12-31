"""Scoped routing experiments. Default execution keeps the upstream top-k."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import os

_policy = ContextVar("magi2_expert_policy", default=None)


@contextmanager
def routing(policy):
    token = _policy.set(policy)
    try:
        yield
    finally:
        _policy.reset(token)


def active():
    return _policy.get()

# The budget limits the removable fraction of normalized squared router
# coefficients per head. It is not an error bound on a predicted pixel.
# First and subsequent physical scans have separate budgets.
BUDGETS = {
    "routing_light": (.005, .015, .40),
    "routing_medium": (.010, .035, .25),
    "routing_high": (.020, .070, .15),
}


class RoutingBase:
    """Optional approximation, independent for each prompt and seed.

    Multiple probes for one trajectory can share a score histogram, but
    unrelated shots must never affect one another's expert choice. The
    sentinel is one past the last legal expert, sorted last and omitted
    from every length list. Tensor shapes stay fixed during ranking.
    """

    def __init__(self, mode, variants, metrics=None):
        if not 1 <= variants <= 12:
            raise ValueError("Invalid MAGI-2 routing batch")
        self.mode = mode
        self.variants = variants
        self.metrics = metrics
        self.sums = None
        self.ctx = None
        self.first = 0
        self.counter = 0
        self.steps = 8
        self.track_rows = os.getenv("MAGI2_T8_RING_ROWS", "0") == "1"
        self.last_scan = False
        self.row_scores = []

    def bind(self, i, ctx):
        import torch
        self.row_scores = []
        if ctx is not self.ctx:
            self.ctx = ctx
            self.offset = None
            if self.variants == 1:
                self.sizes = None
                return
            regions = getattr(ctx, "attention_regions", None)
            if regions:
                lengths = [length for _, length, _, _ in regions]
            else:
                rows = getattr(ctx, "segment_rows", None)
                if not rows or len(ctx.perm) % rows:
                    raise ValueError("Missing shot boundaries for MAGI-2 routing")
                lengths = [rows] * (len(ctx.perm)//rows)
            if sum(lengths) != len(ctx.perm) or len(lengths) % self.variants:
                raise ValueError("Inconsistent shot boundaries for MAGI-2 routing")
            labels = torch.cat([torch.full((size,), j%self.variants, device=ctx.perm.device,
                                            dtype=torch.int64) for j,size in enumerate(lengths)])
            self.offset = labels[ctx.perm].unsqueeze(1)
            self.sizes = torch.tensor([sum(lengths[j::self.variants]) for j in range(self.variants)],
                                      dtype=torch.float32,device=labels.device).view(-1,1)

    def _filter(self, num_experts, ids, w, key, energy, score, cap, minimum, gain):
        import torch
        flat = key.flatten()
        if self.track_rows and not self.last_scan:
            self.row_scores.append(score.sum(0))
        ordered, perm = score.sort(dim=1,stable=True)
        keep = torch.empty_like(score,dtype=torch.bool)
        keep.scatter_(1,perm,ordered.cumsum(1)>cap)
        keep = keep.flatten()
        selected = keep[flat].view_as(ids)
        # Reinstate the strongest expert for any token with low remaining
        # energy, including isolated text, reference and audio tokens.
        weak = (selected*energy).sum(1) < minimum
        best = key.gather(1,w.argmax(1,keepdim=True)).flatten()
        votes = torch.zeros_like(keep,dtype=torch.int32)
        votes.scatter_add_(0,best,weak.to(torch.int32))
        keep |= votes > 0
        selected = keep[flat].view_as(ids)
        chosen = w*selected
        norm = w.sum(1,keepdim=True) / chosen.sum(1,keepdim=True).clamp_min(1e-24)
        updated = torch.where(selected.all(1,keepdim=True),w,chosen*((1.-gain)+gain*norm))
        if self.metrics is not None:
            used = score>0
            actual = used & keep.view_as(score)
            row = torch.stack((used.any(0).sum().float(),actual.any(0).sum().float(),
                               (energy*selected).sum()/len(w),selected.float().mean()))
            self.sums = row if self.sums is None else self.sums.add_(row)
            self.counter += 1
        return ids.masked_fill(~selected,num_experts),updated

    def priority(self):
        import torch
        if not self.row_scores:
            return None
        return torch.stack(self.row_scores).flatten().tolist()

    def finish(self):
        if self.metrics is not None and self.counter:
            before, after, retained, assigned = (self.sums.double()/self.counter).tolist()
            self.metrics.update(expert_policy=self.mode, expert_heads=self.counter,
                                active_before=round(before,3),active_after=round(after,3),
                                assignment_fraction=round(assigned,6),score_energy_fraction=round(retained,6))
        self.ctx = None
        self.row_scores = []


class ExpertBudget(RoutingBase):
    def __init__(self, mode, variants, metrics=None):
        self.early, self.late, self.minimum = BUDGETS[mode]
        super().__init__(mode,variants,metrics)

    def route(self, h, num_experts, ids, w):
        limit = self.early if self.first < 2 else self.late
        key = ids if self.offset is None else ids + self.offset*num_experts
        power = w.square()
        energy = power / power.sum(1,keepdim=True).clamp_min(1e-24)
        score = w.new_zeros(self.variants*num_experts)
        score.scatter_add_(0,key.flatten(),energy.flatten())
        score = score.view(self.variants,num_experts)
        cap = (len(w) if self.sizes is None else self.sizes) * limit
        return self._filter(num_experts,ids,w,key,energy,score,cap,self.minimum,.5)


@contextmanager
def profile(mode, variants, metrics):
    if mode == "full":
        yield None
        return
    if mode in BUDGETS:
        policy = ExpertBudget(mode,variants,metrics)
    else:
        from .t8_guided_routing import GuidedBudget
        policy = GuidedBudget(mode,variants,metrics)
    with routing(policy):
        yield policy
        policy.finish()
