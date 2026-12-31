"""Clip-local precision assignment and exact-order mixed expert accumulation.

Each selected route uses a complete ConvRot or a complete FITQ expert.
Routing probabilities are unchanged. Results are scattered back to their
normal slots before the one FP32 sum. The working area is per layer and
does not hold latent history across user jobs.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from . import stream,t8_projections as projections,t8_branch_sum as reducer,t8_fitq,t8_gather
from .t8_hybrid import PRIORITIES


def select(histogram,maximum,global_order):
    if (histogram.numel()!=4096 or not 0<maximum<4096 or maximum%16):
        raise ValueError("Invalid MAGI-2 precision budget")
    grouped=histogram.view(-1,4096 if global_order else 256)
    best=grouped.argsort(dim=-1,descending=True,stable=True)
    out=torch.zeros_like(grouped,dtype=torch.bool)
    out.scatter_(1,best[:,:maximum if global_order else maximum//16],True)
    return (out&(grouped>0)).view(16,256)


def relevance(x,w,sizes,joint):
    sq=w.square()
    score=sq/sq.sum(-1,keepdim=True).clamp_min(1.e-20)
    if not joint:
        return score
    # Measure mean squared input per token, in tiles for long clips.
    level=torch.cat([part.float().square().mean(-1)for part in x.split(1024)],dim=0)
    level=(level/level.mean(0,keepdim=True).clamp_min(1.e-12)).clamp_(.125,8.)
    score*=level[...,None]
    for part,gain in zip(score.split(sizes),(1.,1.75,3.)):
        part.mul_(gain)
    return score


def decide(x,ids,w,sizes,maximum,joint):
    if (len(sizes)!=3 or sum(sizes)!=len(x)or min(sizes)<0 or len(x)<1
            or x.shape!=(len(w),16,512)or ids.shape!=w.shape or ids.shape!=(len(x),16,8)):
        raise ValueError("Unexpected MAGI-2 modalities or routing geometry")
    index=ids+torch.arange(16,device=x.device)[:,None]*256
    score=relevance(x,w,sizes,joint)
    # Match the independent rulebook even when several tokens tie.
    charge=(score*262144.).round().long().clamp_min_(1)
    tally=torch.zeros(4096,dtype=torch.long,device=x.device)
    tally.scatter_add_(0,index.flatten(),charge.flatten())
    chosen=select(tally,maximum,joint)
    return chosen.flatten()[index]


def choose(src,ids,weights,sizes,profile):
    if profile not in PRIORITIES or profile=="off":
        raise ValueError("Unknown MAGI-2 mixed precision rule")
    joint,maximum=PRIORITIES[profile]
    index=torch.stack(ids,1)
    w=torch.stack(weights,1)
    if isinstance(sizes,projections.Boundaries):
        selected=torch.empty_like(index,dtype=torch.bool)
        for rows,spec in zip(sizes.clips,sizes.counts,strict=True):
            current=decide(src.index_select(0,rows),index.index_select(0,rows),w.index_select(0,rows),
                           spec,maximum,joint)
            selected.index_copy_(0,rows,current)
    else:
        selected=decide(src,index,w,sizes,maximum,joint)
    return selected.unbind(1)

@dataclass
class Head:
    order:torch.Tensor
    weighted:torch.Tensor
    partition:torch.Tensor
    native:int=0
    fitq:int=0

    def positions(self,q):
        return (self.partition[self.native:self.native+self.fitq] if q else self.partition[:self.native])

    def selection(self,q):
        pos=self.positions(q)
        return pos,(self.order[pos]//8).int(),self.weighted[pos]

    @property
    def total(self):return self.native+self.fitq

def divide(ids,w,primary):
    """Within each bank preserve the original stable, ascending expert order.
    Bucket 2 is the sentinel for a removed route and has no payload.
    """
    if (ids.shape!=w.shape or ids.shape!=primary.shape or ids.ndim!=2 or ids.shape[-1]!=8
            or ids.dtype!=torch.long or primary.dtype!=torch.bool or w.dtype!=torch.float32):
        raise ValueError("Invalid MAGI-2 expert dispatch data")
    z=ids.flatten()
    order=z.short().argsort(stable=True)
    bucket=(~primary).flatten().short().masked_fill_(z==256,2)
    location=bucket[order].argsort(stable=True)
    hist=torch.zeros(513,dtype=torch.int32,device=z.device)
    y=(z+256*bucket.long()).clamp_max_(512)
    hist.scatter_add_(0,y,torch.ones_like(y,dtype=torch.int32))
    return Head(order,w.flatten()[order],location),hist

def chunks(heads,hist,batch):
    """Create two compact (possibly empty) staging schedules and check counts."""
    if not 1<=batch<=256 or len(hist)!=len(heads):
        raise ValueError('bad dispatch geometry')
    both=([],[])
    for h,(head,table) in enumerate(zip(heads,hist)):
        if len(table)!=513 or sum(table)!=len(head.order) or min(table)<0:
            raise ValueError('invalid dual-bank histogram')
        for flag in (0,1):
            counts=table[256*flag:256*(flag+1)]
            n=0
            for start,end in stream._coalesced_spans(counts,batch):
                sub=counts[start:end]
                stop=n+sum(sub)
                both[flag].append((h,h*256+start,h*256+end,sub,n,stop))
                n=stop
            if flag:head.fitq=n
            else:head.native=n
        if head.total+table[512]!=len(head.order):
            raise ValueError('missing branches in dual-bank schedule')
    return both

class Slots(projections.CompactSum):
    """First reader retains only its routed terms. Second fills the same
    branch buffer in the original order, regardless of the order of readers.
    """
    def __init__(self,meta,example,q,*,prior=None):
        self.meta=meta
        self.q=q
        self.total=meta.fitq if q else meta.native
        self.n=0
        self.positions=None if prior is None else meta.positions(q)
        self.storage=example.new_empty((len(meta.order) if prior is not None else self.total,512))
        if prior is not None:
            from .t8_int4 import record_aligned
            record_aligned(self)
            other=meta.positions(not q)
            if prior.shape!=(len(other),512):raise ValueError('first stream size mismatch')
            if len(other):self.storage.index_copy_(0,other,prior)
    def write(self,offset,y):
        end=offset+len(y)
        if offset!=self.n or end>self.total or y.shape!=(end-offset,512) or y.dtype!=self.storage.dtype:
            raise ValueError('invalid expert contribution')
        if self.positions is None:self.storage[offset:end].copy_(y)
        else:self.storage.index_copy_(0,self.positions[offset:end],y)
        self.n=end
    def finish(self):
        if self.n!=self.total:raise ValueError('incomplete bank dispatch')
        if self.positions is None:return self.storage
        if not self.meta.total:return self.storage.new_zeros((len(self.storage)//8,512),dtype=torch.float32)
        return reducer.reduce_sum(self.storage,self.meta.weighted,self.meta.order,self.meta.total,serial=True)

def route(moe,src,choose,policy=None):
    rows,H,D=src.shape
    if D!=512 or H!=16 or moe.num_experts!=256 or moe.top_k!=8:
        raise ValueError("Incompatible MAGI-2 expert geometry")
    router=moe.router.weight.view(H,256,D)
    bias=moe.router.expert_bias.view(H,256)
    ids=[]; weights=[]
    for h in range(H):
        p=torch.sigmoid(projections.router(src[:,h],router[h],getattr(moe,'_t8_clips',None)))
        selected=(p+bias[h]).topk(8,dim=-1).indices
        w=F.normalize(p.gather(1,selected),p=1,dim=-1,eps=1.e-12)*moe.route_scale
        ids.append(selected)
        weights.append(w)
    native=choose(src,ids,weights)
    if len(native)!=16:raise ValueError("Expected 16 routing heads")
    heads=[]; hists=[]
    for h,(sel,w,keep) in enumerate(zip(ids,weights,native,strict=True)):
        if policy is not None:sel,w=policy.route(h,256,sel,w)
        obj,hist=divide(sel,w,keep)
        heads.append(obj)
        hists.append(hist)
    return heads,torch.stack(hists).tolist()

def compute(moe,x,options,interrupt,staging,banks,choose,policy=None):
    if x.dtype!=torch.bfloat16 or not x.is_cuda or not options.prefetch:
        raise ValueError('row dispatch requires CUDA bf16 prefetch')
    if options.int4_kernel!='aligned' or options.projection_policy!='per_clip':
        raise ValueError("Mixed expert dispatch requires per_clip and aligned")
    src=x.view(len(x),16,512)
    heads,hist=route(moe,src,choose,policy)
    schedule=chunks(heads,hist,options.experts_per_batch)
    terms=[sum(a[-1]-a[-2]for a in bank) for bank in schedule]
    first=int(terms[1]<terms[0])
    required=2*512*(min(terms)+len(x)*8)
    room=stream._cuda_headroom(x.device)
    limit=min(16384,max(2048,options.token_chunk*(32 if stream.can_use_triton_swiglu(src.device,src.dtype)else 8)))
    # Heads are independent. Two staging workers can overlap reads without
    # changing which expert supplies any term or its place in the sum.
    from . import t8_bank_io
    if min(terms) and t8_bank_io.allow(options,banks,x.device,2*512*16*len(x),staging,room):
        return t8_bank_io.interleave(src,options,interrupt,staging,banks,heads,
                                     schedule,terms,first,limit)
    if getattr(staging,'_t8_mixed_peer',None) is not None:
        t8_bank_io.release(staging)
    if room<required+2*1024**3:
        raise RuntimeError(f"逐专家选精度还需要约 {required/2**30:.2f} GiB 临时显存。请减少同时生成的镜头或关闭逐专家选精度。")
    stash=[x.new_empty((0,512)) for _ in range(16)]
    output=torch.empty_like(src)
    read=[0,0]
    for q in (first,1-first):
        interrupt()
        gate,down=banks[q]
        if gate.fmt!=down.fmt or gate.fmt!=('fitq2'if q else 'convrot_w4a4'):
            raise ValueError("Each expert must have a matching gate and down projection")
        chunks_=schedule[q]
        second=q!=first
        done=set()
        start_bytes=staging.direct_bytes
        def end(h,slots):
            if h in done:raise ValueError('repeated head')
            done.add(h)
            if second:
                output[:,h].copy_(slots.finish())
                stash[h]=None
            else:stash[h]=slots.finish()
        if chunks_:
            cls=t8_fitq.Reader if q else stream.BankReader
            with cls(gate,down,x.device,True,staging=staging)as reader:
                if reader.pool is None:raise RuntimeError("Missing MAGI-2 staging pool")
                pending=[]
                active=None
                width={"auto":256,"standard":options.experts_per_batch,
                       "exact":options.experts_per_batch,"wide128":128,"wide256":256}[options.io_window]
                items=t8_gather.io_batches(reader,chunks_,max(width,options.experts_per_batch))
                for entry,(gs,ds) in zip(chunks_,items,strict=True):
                    h,lo,hi,lengths,begin,stop=entry
                    if h!=active:
                        if active is not None:
                            end(active,acc)
                            del acc
                        active=h
                        interrupt()
                        hsrc=gate.encode(src[:,h],h) if q else stream.rotate(src[:,h])
                        _,tok,w=heads[h].selection(q)
                        acc=Slots(heads[h],src,q,prior=stash[h] if second else None)
                    if len(pending)>1:pending.pop(0).synchronize()
                    stream._run_expert_batch(hsrc,tok,w,begin,stop,lengths,gs,ds,gate,down,options,limit,acc)
                    pending.append(torch.cuda.current_stream(src.device).record_event())
                    del gs,ds
                end(active,acc)
                del acc,hsrc,tok,w
        for h in range(16):
            if h not in done:
                if len(heads[h].positions(q)):raise RuntimeError("Missing expert contribution")
                end(h,Slots(heads[h],src,q,prior=stash[h] if second else None))
        read[q]=staging.direct_bytes-start_bytes
    if any(v is not None for v in stash):raise RuntimeError("Unconsumed MAGI-2 experts")
    info=dict(first=first,transfers=read,terms=terms,workspace=required,
              experts=[sum(sum(k>0 for k in e[3])for e in seq) for seq in schedule])
    return output.flatten(1),info

def execute(moe,x,sizes,options,interrupt,staging,policy):
    native=moe._t8_native_experts
    fitq=(moe.source_W_gate_up,moe.source_W_down)
    def assign(src,ids,w):
        return choose(src,ids,w,sizes,options.int4_priority)
    answer,details=compute(moe,x,options,interrupt,staging,(native,fitq),assign,policy)
    moe._t8_assignments=details
    return answer
