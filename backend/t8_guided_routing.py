"""Phase- and modality-dependent routing for independent MAGI-2 clips.

The reference top-k pass precedes this optional filter. Every threshold is
a fraction of router scores, never a bound on image or audio quality.
No historical clip or reference output is required at run time.
"""
from __future__ import annotations
import math

from .t8_routing import RoutingBase

# Per 1000 units of normalized, weighted router energy. Rows index the
# initial, early, middle and final denoising phases. Columns index six
# groups of six consecutive MoE layers, starting at transformer layer 2.
_BALANCED = (
    (20,12,15,29,31,29), (18,24,40,75,65,21),
    (45,55,126,104,110,86), (55,70,117,112,106,63))
_EARLY = (
    (14,8,10,18,18,19), (13,18,34,58,58,17),
    (55,74,155,115,121,102), (88,102,147,134,127,78))
# Audio, text. Video carries unit weight.
_A, _B, _C, _D = (1.,1.), (1.7,3.), (2.3,4.7), (4.,5.5)
_FOCUS = (
    (_A,_A,_B,_C,_D,_D), (_A,_B,_C,_C,_C,_D),
    (_B,_B,_C,_C,_C,_D), (_B,_B,_C,_C,_C,_D))

PLANS = {
    "guided_balanced": (_BALANCED, 1., .15, .15),
    "guided_early": (_EARLY, 1., .15, .15),
    "guided_gentle": (_BALANCED, .62, .20, .18),
}


def phase(index, steps):
    if not 0 <= index < steps:
        raise ValueError("Invalid MAGI-2 denoising index")
    if index == 0:
        return 0
    if index < max(2,steps//4):
        return 1
    return 2 if index < math.ceil(steps*.625) else 3


class GuidedBudget(RoutingBase):
    def __init__(self, mode, variants, metrics=None):
        self.rates,self.multiplier,self.minimum,self.gain = PLANS[mode]
        self.previous = self.focus = self.rate = None
        super().__init__(mode,variants,metrics)

    def bind(self,i,ctx):
        import torch
        if ctx is not self.ctx:
            self.previous = self.focus = None
            if len(ctx.sizes) != 3 or sum(ctx.sizes) != len(ctx.perm) or min(ctx.sizes)<0:
                raise ValueError("Expected MAGI-2 video, audio and text rows")
        super().bind(i,ctx)
        group = (i-2)//6
        if not 0 <= group < 6:
            self.rate = None
            return
        p = phase(self.first,self.steps)
        self.rate = self.rates[p][group]*self.multiplier/1000.
        focus = _FOCUS[p][group]
        if self.previous != focus:
            # ForwardContext stores rows sorted by modality, including for
            # multiple independent clips and for parallel denoising clocks.
            self.focus = torch.empty((len(ctx.perm),1),dtype=torch.float32,device=ctx.perm.device)
            for part,value in zip(self.focus.split(list(ctx.sizes)),(1.,*focus)):
                part.fill_(value)
            self.previous = focus

    def route(self,h,num_experts,ids,w):
        import torch
        if self.rate is None or self.focus is None or len(w) != len(self.focus):
            raise ValueError("Missing MAGI-2 expert layer boundaries")
        key = ids if self.offset is None else ids+self.offset*num_experts
        power = w.square()
        energy = power/power.sum(1,keepdim=True).clamp_min(1.e-24)
        # Integer accumulation avoids row-order-dependent additions when
        # scheduling a batch or running another simultaneous clock.
        scaled = (energy*(2**20)*self.focus).round().long().clamp_min_(1)
        score = torch.zeros(self.variants*num_experts,dtype=torch.int64,device=w.device)
        score.scatter_add_(0,key.flatten(),scaled.flatten())
        score = score.view(self.variants,num_experts).float()/float(2**20)
        cap = score.sum(1,keepdim=True)*self.rate
        return self._filter(num_experts,ids,w,key,energy,score,cap,self.minimum,self.gain)

    def finish(self):
        self.focus = self.previous = None
        super().finish()
