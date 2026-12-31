"""Optional reuse of exact whole denoiser calls across shot comparisons.

No predicted or nearest timestep matches. The key includes the actual ordered
batch and both realized time embeddings. An entry is a private CPU copy of the
entire output returned by StreamingTransformer. Only ShotCache publishes it,
after the last shot has completed and the weights have been checked again.
"""
from __future__ import annotations
import torch
from .t8_shot_cache import _tensor,_value


class Predictions:
    def __init__(self,signature,prior,limit):
        self.signature=signature
        self.prior=prior
        self.limit=limit
        self.pending={}
        self.staged=0
        self.hits=[]
        self.count=0

    def bind(self,model):
        return CachedCalls(self,model)

    def remember(self,key,result):
        if key in self.pending or result.nbytes+self.staged>self.limit:
            return
        self.pending[key]=(self.prior[key] if key in self.prior else
                result.detach().to('cpu',copy=True,memory_format=torch.contiguous_format))
        self.staged+=result.nbytes

    def retain(self,limit):
        # Final latents take priority. Within each denoising run keep early
        # calls first, as prefixes are most likely to match another schedule.
        out={}
        total=0
        for entries in (self.pending,self.prior):
            for key,value in entries.items():
                if key not in out and value.nbytes+total<=limit:
                    out[key]=value
                    total+=value.nbytes
        return out,total


class CachedCalls:
    def __init__(self,owner,model):
        self.owner=owner
        self.model=model
        self.prefix=None
        self.hit=False

    @property
    def segment_rows(self):
        return getattr(self.model,'segment_rows',None)

    def bind_sequence(self,group,count):
        self.model.bind_sequence(group,count)
        h=self.owner.signature.copy()
        _value(h,('denoiser-call-v1',str(group.device),group.spatial,count,
                  tuple(group.attention_regions),tuple(tuple(s.grid)for s in group.clips)))
        for tensor in (group.text,group.coords,group.modality):
            _tensor(h,tensor)
        self.prefix=h
        self.bound=(group.text,group.coords,group.modality)

    def __call__(self,x,text,coords,modality,time_features,valid):
        if self.prefix is None or any(a is not b for a,b in zip(self.bound,(text,coords,modality))):
            raise ValueError('MAGI-2 step cache requires matching bound inputs')
        h=self.prefix.copy()
        _value(h,valid)
        if getattr(self.model,"int4_opening",False) is True:
            _value(h,"opening-int4-v1")
        _tensor(h,x)
        _tensor(h,time_features)
        key=h.digest()
        owner=self.owner
        owner.count+=1
        previous=owner.prior.get(key)
        self.hit=previous is not None
        if self.hit:
            owner.hits.append(owner.count)
            result=previous.to(device=x.device,copy=True)
        else:
            result=self.model(x,text,coords,modality,time_features,valid)
        owner.remember(key,result)
        return result
