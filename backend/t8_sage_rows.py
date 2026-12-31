"""Tokenwise INT8 attention with MAGI-2 sink and grouped query heads.

One scale per token per head. Q and K stay quantized through the integer
matrix product. Each softmax starts with the exact zero-valued sink at
the translated logit. No repeated copy of K/V and no NxN temporary.
"""
import logging

import torch

from .grouped import triton
from .t8_sage import _compatible, _MAX_SCRATCH

log = logging.getLogger(__name__)
_failed_devices = set()

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _encode(X, Means, Sinks, Packed, Scales, Initial, length, padded,
                H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                STEP: tl.constexpr, QUERY: tl.constexpr):
        start = tl.program_id(0)*STEP
        h = tl.program_id(1)
        n = start + tl.arange(0,STEP)
        d = tl.arange(0,D)
        src = (n*H+h)[:,None]*D+d[None,:]
        dst = (h*padded+n)[:,None]*D+d[None,:]
        x = tl.load(X+src,n[:,None]<length,0.).to(tl.float32)
        mean = tl.load(Means+(h//(H//G))*D+d).to(tl.float32)
        if QUERY:
            x = x*(1.4426950408889634*D**-0.5)
            correction = tl.sum(x*mean[None,:],axis=1)
            initial = tl.load(Sinks+h).to(tl.float32)*1.4426950408889634-correction
            tl.store(Initial+h*padded+n,initial)
        else:
            x = tl.where(n[:,None]<length,x-mean[None,:],0.)
        scale = tl.maximum(tl.max(tl.abs(x),axis=1)*(1./127.),1.e-30)
        r = x/scale[:,None]
        tl.store(Scales+h*padded+n,scale)
        tl.store(Packed+dst,(r+tl.where(r>=0.,.5,-.5)).to(tl.int8))

    @triton.jit
    def _values(V, Packed, length, padded, G: tl.constexpr, D: tl.constexpr):
        n = tl.program_id(0)*64+tl.arange(0,64)
        h = tl.program_id(1)
        d = tl.arange(0,D)
        src = (n*G+h)[:,None]*D+d[None,:]
        dst = (h*padded+n)[:,None]*D+d[None,:]
        v = tl.load(V+src,n[:,None]<length,0.)
        tl.store(Packed+dst,v.to(tl.float16))

    @triton.jit
    def _attend(Q, K, V, Qscale, Kscale, Initial, Out, length, padded,
                H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                M: tl.constexpr, B: tl.constexpr):
        # Neighbouring programs reuse each K/V group before moving on.
        pid = tl.program_id(0)
        t = (pid//(H//G))%(padded//M)
        h = pid//((H//G)*(padded//M))*(H//G)+pid%(H//G)
        g = h//(H//G)
        u = t*M+tl.arange(0,M)
        d = tl.arange(0,D)
        q = tl.load(Q+(h*padded+u)[:,None]*D+d[None,:])
        qs = tl.load(Qscale+h*padded+u)
        peak = tl.load(Initial+h*padded+u)
        total = tl.full((M,),1.,tl.float32)
        acc = tl.zeros((M,D),tl.float32)
        for block in range(0,tl.cdiv(length,B)):
            a = block*B+tl.arange(0,B)
            offsets = (g*padded+a)[:,None]*D+d[None,:]
            k = tl.load(K+offsets)
            ks = tl.load(Kscale+g*padded+a)
            dot = tl.dot(q,tl.trans(k),out_dtype=tl.int32).to(tl.float32)*(qs[:,None]*ks[None,:])
            dot = tl.where(a[None,:]<length,dot,-float('inf'))
            high = tl.maximum(peak,tl.max(dot,axis=1))
            decay = tl.exp2(peak-high)
            prob = tl.exp2(dot-high[:,None])
            total = total*decay+tl.sum(prob,axis=1)
            values = tl.load(V+offsets)
            weighted = tl.dot(prob.to(tl.float16),values,out_dtype=tl.float16)
            acc = acc*decay[:,None]+weighted
            peak = high
        target = (u*H+h)[:,None]*D+d[None,:]
        tl.store(Out+target,acc/total[:,None],u[:,None]<length)


def _padded(n,h,g,d):
    p = (n+127)//128*128
    scratch = p*((h+3*g)*d+4*(2*h+g))+4*g*d
    if (n < 1 or not 0<g<=h<=65535 or h%g or d not in (64,128)
            or p*h*d>=2**31 or scratch>_MAX_SCRATCH):
        return 0
    return p


def _run(q,k,v,sinks,out,p,*,rotation=False):
    n,h,d = q.shape
    g = k.shape[1]
    with torch.cuda.device(q.device), torch.autocast("cuda",enabled=False):
        qi = q.new_empty((h,p,d),dtype=torch.int8)
        ki = q.new_empty((g,p,d),dtype=torch.int8)
        qs = q.new_empty((h,p),dtype=torch.float32)
        ks = q.new_empty((g,p),dtype=torch.float32)
        gate = torch.empty_like(qs)
        values = q.new_empty((g,p,d),dtype=torch.float16)
        mean = k.mean(dim=0)
        s = sinks.contiguous()
        if rotation:
            from .t8_sage_hadamard import encode
            zero=q.new_zeros(1,h,d)
            encode(q,mean,qi,qs,center=zero,width=p,shift=gate)
            gate.neg_().add_(s.float()[:,None],alpha=1.4426950408889634)
            encode(k,mean,ki,ks)
        else:
            _encode[(p//128,h)](q,mean,s,qi,qs,gate,n,p,h,g,d,128,True,num_warps=4)
            _encode[(p//64,g)](k,mean,s,ki,ks,gate,n,p,g,g,d,64,False,num_warps=4)
        _values[(p//64,g)](v,values,n,p,g,d,num_warps=4)
        _attend[(p//128*h,)](qi,ki,values,qs,ks,gate,out,n,p,h,g,d,128,64,
                              num_warps=8,num_stages=3)


@torch.inference_mode()
def try_rows(q,k,v,sinks,out):
    if (triton is None or not q.is_cuda or torch.version.hip or q.device in _failed_devices
            or not _compatible(q,k,v,sinks,out) or torch.cuda.get_device_capability(q.device)[0]<8):
        return False
    p = _padded(len(q),q.size(1),k.size(1),q.size(2))
    if not p:
        return False
    try:
        _run(q,k,v,sinks,out,p)
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    except Exception as exc:
        _failed_devices.add(q.device)
        log.warning("MAGI-2 tokenwise attention unavailable on %s: %s",q.device,exc)
        return False
