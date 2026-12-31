# SPDX-License-Identifier: Apache-2.0
"""Experimental FITQ projection math. No changes to the model files or LoRA."""
from __future__ import annotations
import torch
from .grouped import triton
from . import t8_fitq_codec as codec, t8_fitq_gpu

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _encode(X,Q,S,K:tl.constexpr,BLOCK:tl.constexpr,INT:tl.constexpr):
        row=tl.program_id(0)
        j=tl.arange(0,BLOCK)
        x=tl.load(X+row*K+j,j<K,0.).to(tl.float32)
        peak=tl.maximum(tl.max(tl.abs(x),0),1.e-20)
        if INT:
            v=tl.extra.cuda.libdevice.rint(tl.clamp(x*(127./peak),-127.,127.))
            tl.store(S+row,peak*(1./127.))
        else:
            v=tl.clamp(x*(448./peak),-448.,448.)
            tl.store(S+row,peak*(1./448.))
        tl.store(Q+row*K+j,v,j<K)

    @triton.jit
    def _finish(Z,SX,SW,OUT,N:tl.constexpr,B:tl.constexpr):
        pid=tl.program_id(0)
        i=pid//(N//B)
        j=pid%(N//B)*B+tl.arange(0,B)
        z=tl.load(Z+i*N+j).to(tl.float32)
        sx=tl.load(SX+i)
        sw=tl.load(SW+j)
        tl.store(OUT+i*N+j,z*(sx*sw))

    @triton.jit
    def _gmm(X,W,SX,SW,Tab,Y,UNIT,N:tl.constexpr,K:tl.constexpr,
             BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,INT:tl.constexpr,
             FAST:tl.constexpr,GM:tl.constexpr):
        pid=tl.program_id(0)
        nt=N//BN
        if GM>1:
            start_group=pid//(GM*nt)*GM
            count=tl.minimum(GM,tl.num_programs(0)//nt-start_group)
            t=start_group+pid%(GM*nt)%count
            col=pid%(GM*nt)//count
        else:
            t=pid//nt
            col=pid%nt
        lo=tl.load(Tab+3*t)
        hi=tl.load(Tab+3*t+1)
        expert=tl.load(Tab+3*t+2)
        i=lo+tl.arange(0,BM)
        j=col*BN+tl.arange(0,BN)
        w=expert*N+j
        a=tl.arange(0,BK)
        if INT:
            acc=tl.zeros((BM,BN),tl.int32)
        else:
            acc=tl.zeros((BM,BN),tl.float32)
        for r in range(K//BK):
            ix=r*BK+a
            if INT:
                x=tl.load(X+i[:,None]*K+ix[None,:],i[:,None]<hi,0)
            else:
                x=tl.load(X+i[:,None]*K+ix[None,:],i[:,None]<hi,0.)
            b=tl.load(W+w[:,None]*K+ix[None,:])
            if INT:
                acc=tl.dot(x,tl.trans(b),acc,out_dtype=tl.int32)
            elif FAST:
                acc=tl.dot(x,tl.trans(b),acc,max_num_imprecise_acc=BK)
            else:
                acc=tl.dot(x,tl.trans(b),acc,max_num_imprecise_acc=0)
        left=tl.load(SX+i,i<hi,0.)
        right=tl.load(SW+w)*UNIT
        out=acc.to(tl.float32)*(left[:,None]*right[None,:])
        tl.store(Y+i[:,None]*N+j[None,:],out,i[:,None]<hi)

def encode(x,integer):
    k=x.size(-1)
    if x.dtype!=torch.bfloat16 or not x.is_cuda or not x.is_contiguous() or not 0<x.numel()<2**31 or k>16384:
        raise ValueError('Invalid activation for FITQ row conversion')
    q=torch.empty_like(x,dtype=torch.int8 if integer else torch.float8_e4m3fn)
    s=torch.empty(x.shape[:-1],device=x.device,dtype=torch.float32)
    _encode[(s.numel(),)](x,q,s,k,triton.next_power_of_2(k),integer,num_warps=4 if k<=4096 else 8)
    return q,s

def expand_bank(bank,packed,integer):
    words,s=packed[:2]
    n,k=codec._shape(words,s,bank.code,bank.unit)
    if words.ndim!=3 or not words.is_cuda or bank.code not in codec.BANK_CODES:
        raise ValueError('Expected FITQ expert bank')
    if not integer and bank.code not in codec.BANK_135:
        raise ValueError('FP8 is not lossless for this expert code')
    # e4m3 represents every unscaled level of the 8-value codecs. With
    # integer weights twice the level gives exact signed codes for all five.
    dt=torch.int8 if integer else torch.float8_e4m3fn
    factor=2 if integer else 1
    w=t8_fitq_gpu.expand(words,s,(len(words),n,k),codec.CODES[bank.code],bank.unit,dt,False,raw=factor)
    return w,s,float(bank.unit)/factor

def grouped_encoded(xq,wq,groups,*,bn=128,bk=64,warps=4,stages=3,gm=1,fast=False):
    x,a=xq
    w,b,unit=wq
    experts,n,k=w.shape
    if (x.dtype!=w.dtype or x.dtype not in (torch.int8,torch.float8_e4m3fn)
            or x.shape!=(groups.rows,k) or x.device!=w.device or len(groups.counts)!=experts
            or a.shape!=(len(x),) or b.shape!=(experts,n) or n%bn or k%bk or not len(x)
            or any(not z.is_contiguous()or z.device!=x.device for z in (x,w,a,b))
            or max(x.numel(),w.numel(),len(x)*n)>=2**31):
        raise ValueError('Invalid FITQ expert grouping')
    tab=groups.device_table(x.device)
    out=x.new_empty((len(x),n),dtype=torch.bfloat16)
    _gmm[(len(tab)*(n//bn),)](x,w,a,b,tab,out,unit,n,k,groups.bm,bn,bk,x.dtype==torch.int8,
            fast,gm,num_warps=warps,num_stages=stages)
    return out

def expert(x,bank,packed,groups,integer,**options):
    w=expand_bank(bank,packed,integer)
    return grouped_encoded(encode(x,integer),w,groups,**options)

def prepare_dense(w,integer=False):
    q,s=encode(w,integer)
    one=None if integer else torch.ones((),device=w.device,dtype=torch.float32)
    return q,s,one

def dense(x,packed,*,out=None,fast=False):
    w,sw,one=packed
    integer=w.dtype==torch.int8
    q,sx=encode(x,integer)
    if integer:
        z=torch._int_mm(q,w.T)
    else:
        z=torch._scaled_mm(q,w.T,one,one,out_dtype=torch.bfloat16,use_fast_accum=fast)
    n=len(w)
    if out is None:out=x.new_empty((len(x),n))if integer else z
    if (n%512 or z.shape!=out.shape or z.numel()>=2**31 or out.device!=x.device
            or out.dtype!=x.dtype or not out.is_contiguous()or not z.is_contiguous()):
        raise ValueError('Invalid FITQ dense projection')
    _finish[(len(x)*(n//512),)](z,sx,sw,out,n,512,num_warps=4)
    return out


# The numerical choice must be explicit. Loading a new compressed model or
# switching the attention backend never changes the projection precision.
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from functools import lru_cache
from .t8_fitq_mm import note

@lru_cache(maxsize=16)
def _validated_device(device):
    return (triton is not None and torch.version.hip is None and device.type=='cuda'
            and torch.cuda.get_device_capability(device) in ((8,0),(8,6),(8,9),(9,0),(12,0)))

def available(arch,part,mode):
    # SM90 can lower specific small-group e4m3 dots to fp16.
    if arch not in ((8,0),(8,6),(8,9),(9,0),(12,0)) or part not in ('DENSE','EXPERT'):
        return False
    if mode=='int8':
        return part=='EXPERT' or hasattr(torch,'_int_mm')
    if mode!='fp8' or not hasattr(torch,'float8_e4m3fn'):
        return False
    if part=='EXPERT':
        return arch in ((8,9),(12,0))
    return arch in ((8,9),(9,0),(12,0)) and hasattr(torch,'_scaled_mm')

@lru_cache(maxsize=64)
def _probe(device,part,choice):
    """Bounded, local startup check for an explicitly requested arithmetic path."""
    if not available(torch.cuda.get_device_capability(device),part,choice):
        return False
    from types import SimpleNamespace
    from .grouped import prepare_groups
    integer=choice=='int8'
    try:
        with torch.cuda.device(device),torch.inference_mode():
            # Use a private generator. Model seeds, prompt and weights stay untouched.
            gen=torch.Generator(device=device).manual_seed(629)
            x=torch.randn((256,512),dtype=torch.bfloat16,device=device,generator=gen)
            x[0].zero_()
            if part=='DENSE':
                w=torch.randn((512,512),dtype=x.dtype,device=device,generator=gen)
                ref=x@w.T
                actual=dense(x,prepare_dense(w,integer))
            else:
                code='fq2' if integer else 'fq1p25'
                bank=SimpleNamespace(code=code,unit=.125)
                words=torch.randint(-2147483648,2147483647,(3,32,32*codec.CODES[code].words),
                                    dtype=torch.int32,device=device,generator=gen)
                scales=torch.rand((3,512),device=device,generator=gen)*.1+.01
                weights=codec.unpack(words,scales,code,bank.unit)
                counts=(157,0,99)
                ref=torch.cat([a@b.T for a,b in zip(x.split(counts),weights) if len(a)])
                actual=expert(x,bank,(words,scales),prepare_groups(counts),integer)
            error=(actual.float()-ref.float()).norm()/ref.float().norm().clamp_min(1.e-9)
            ok=bool((error < (.025 if integer else .065)) & (actual[0]==0).all())
            if not ok:
                logging.getLogger(__name__).warning('FITQ %s %s numerical probe failed on %s',part,choice,device)
            return ok
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        # Never retry device faults as a different operation.
        msg=str(exc).lower()
        unsupported=(type(exc).__module__.startswith('triton.') or isinstance(exc,(NotImplementedError,TypeError))
                     or any(s in msg for s in ('not implemented','not supported','unsupported','requires sm','no available kernel')))
        if not unsupported or any(s in msg for s in ('cuda error:','illegal memory','out of memory','device-side assert')):
            raise
        logging.getLogger(__name__).warning('FITQ %s %s capability check failed: %s',part,choice,exc)
        return False

_bad=set()
_precision=ContextVar('magi2_fitq_precision',default=('bf16','bf16'))

@contextmanager
def scope(options):
    """Keep simultaneous workflows, nested passes and interruptions independent."""
    modes=(getattr(options,'fitq_dense','bf16'),getattr(options,'fitq_experts','bf16'))
    if modes!=('bf16','bf16') and getattr(options,'fitq_precision_window','all')=='middle':
        from .t8_attention import _PHASE
        phase=_PHASE.get()
        if not phase or phase[1] is None or phase[0]<=0 or phase[2]<1 or phase[0]+phase[2]>=phase[1]:
            modes=('bf16','bf16')
            note('fitq_protected_layer_calls')
    token=_precision.set(modes)
    try:
        yield
    finally:
        _precision.reset(token)

def _mode(part,device):
    choice=_precision.get()[int(part=='EXPERT')]
    if (choice not in ('fp8','int8') or torch.is_grad_enabled() or device.type!='cuda'
            or (part,device,choice) in _bad or not _validated_device(device)
            or torch.cuda.is_current_stream_capturing() or torch.are_deterministic_algorithms_enabled()):
        return None
    return choice if _probe(device,part,choice) else None

def _disable(part,dev,choice,exc):
    if not (type(exc).__module__.startswith('triton.')or isinstance(exc,NotImplementedError)):
        raise exc
    _bad.add((part,dev,choice))
    note('fitq_fast_fallbacks')
    logging.getLogger(__name__).warning('FITQ %s %s unavailable on %s: %s',part,choice,dev,exc)

def weight(matrix,w):
    if getattr(matrix,'fmt',None)!='fitq2' or w.dtype!=torch.bfloat16 or not w.is_contiguous():
        return w
    mode=_mode('DENSE',w.device)
    if mode is None or w.ndim!=2 or len(w)%512 or w.size(1)%32 or w.size(1)>16384:
        return w
    try:
        with torch.cuda.device(w.device):
            return w,prepare_dense(w,mode=='int8'),mode
    except Exception as exc:
        _disable('DENSE',w.device,mode,exc)
        return w

def linear(x,state,out=None):
    if isinstance(state,tuple):
        w,packed,mode=state
        if (x.dtype==torch.bfloat16 and x.is_contiguous() and x.ndim==2 and 128<=len(x)<=16384
                and len(x)%8==0 and (out is None or out.is_contiguous())
                and ('DENSE',w.device,mode) not in _bad):
            try:
                with torch.cuda.device(w.device):
                    result=dense(x,packed,out=out)
                note('fitq_dense_'+mode+'_calls')
                return result
            except Exception as exc:
                _disable('DENSE',w.device,mode,exc)
    else:
        w=state
    if out is None:return torch.nn.functional.linear(x,w)
    return torch.mm(x,w.T,out=out)

def expert_mode(head,options,gate,down):
    if (not options.fast_grouped_mm or options.int4_kernel=='unpack' or
            head.dtype!=torch.bfloat16 or head.ndim!=2 or head.size(-1)!=512
            or down.fmt!='fitq2'):
        return None
    if _precision.get()[1]=='fp8' and (gate.code not in codec.BANK_135 or down.code not in codec.BANK_135):
        return None
    return _mode('EXPERT',head.device)

def run(x,bank,parts,groups,mode):
    if ('EXPERT',x.device,mode) not in _bad:
        try:
            with torch.cuda.device(x.device):
                y=expert(x,bank,parts,groups,mode=='int8')
            note('fitq_expert_'+mode+'_calls')
            return y
        except Exception as exc:
            _disable('EXPERT',x.device,mode,exc)
    from .grouped import grouped_mm
    return grouped_mm(x,bank.decode(parts),groups,fast=True)


# Variant B. Fuse activation conversion with the existing routing and FWHT.
if triton is not None:
    @triton.jit
    def _int_row(z):
        peak=tl.maximum(tl.max(tl.abs(z),0),1.e-20)
        return tl.extra.cuda.libdevice.rint(tl.clamp(z*(127./peak),-127.,127.)),peak*(1./127.)

    @triton.jit
    def _select(X,Index,Q,S,K:tl.constexpr):
        row=tl.program_id(0)
        src=tl.load(Index+row)
        col=tl.arange(0,K)
        z=tl.load(X+src*K+col).to(tl.float32)
        value,scale=_int_row(z)
        tl.store(S+row,scale)
        tl.store(Q+row*K+col,value)

    @triton.jit
    def _gate_encode(P,Signs,Q,S,K:tl.constexpr,R:tl.constexpr,LOG:tl.constexpr):
        row=tl.program_id(0)
        j=tl.arange(0,K)
        ix=row*(K*2)+j
        gate=tl.minimum(tl.load(P+ix).to(tl.float32),7.)
        up=tl.clamp(tl.load(P+ix+K).to(tl.float32),-7.,7.)
        mask=tl.load(Signs+j//32).to(tl.uint32)
        neg=(mask>>(j%32))&1
        hidden=(gate*tl.sigmoid(1.702*gate)*(up+1.)).to(tl.bfloat16)
        x=hidden.to(tl.float32)*tl.where(neg==0,1.,-1.)
        # The last butterfly distance is R/2. Multiple blocks can share
        # the same row peak without mixing signs or crossing blocks.
        for s in tl.static_range(LOG):
            y=tl.reshape(x,(K//(2<<s),2,1<<s))
            a,b=tl.split(tl.permute(y,(0,2,1)))
            x=tl.reshape(tl.permute(tl.join(a+b,a-b),(0,2,1)),(K,))
        z=(x*(R**-0.5)).to(tl.bfloat16).to(tl.float32)
        value,scale=_int_row(z)
        tl.store(S+row,scale)
        tl.store(Q+row*K+j,value)

def select_int(head,take):
    if (head.dtype!=torch.bfloat16 or head.ndim!=2 or head.size(1)!=512 or not head.is_contiguous()
            or take.ndim!=1 or not take.is_contiguous() or take.dtype not in (torch.int32,torch.int64)
            or take.device!=head.device or not head.is_cuda or not 0<len(take)<=65536):
        raise ValueError("Incompatible FITQ routed inputs")
    q=head.new_empty((len(take),512),dtype=torch.int8)
    s=head.new_empty(len(take),dtype=torch.float32)
    _select[(len(take),)](head,take,q,s,512,num_warps=2)
    return q,s

def gate_int(pair,sign,block,warps=2):
    from .t8_fitq_gate import compatible
    if not pair.is_cuda or not compatible(pair,sign,block):
        raise ValueError("Incompatible FITQ gate inputs")
    q=pair.new_empty((len(pair),2048),dtype=torch.int8)
    s=pair.new_empty(len(pair),dtype=torch.float32)
    _gate_encode[(len(pair),)](pair,sign,q,s,2048,block,block.bit_length()-1,num_warps=warps)
    return q,s


_paired=set()
def accelerated_pair(head,take,gate,down,gs,ds,groups):
    """Return None on a rejected layout, never retry a failed CUDA execution."""
    dev=head.device
    key=(dev,gate.code,down.code,down.block,take.dtype,groups.bm)
    if (not head.is_contiguous()or not take.is_contiguous() or not 0<len(take)<=65536
            or take.dtype not in (torch.int32,torch.int64)or down.block not in (512,1024)
            or groups.rows!=len(take) or ('PAIR',dev,'int8')in _bad or ('EXPERT',dev,'int8')in _bad):
        return None
    sign=ds[2][0]
    fresh=key not in _paired
    try:
        with torch.cuda.device(dev):
            inputs=select_int(head,take)
            pair=grouped_encoded(inputs,expand_bank(gate,gs,True),groups)
            hidden=gate_int(pair,sign,down.block,2)
            if fresh:
                from .t8_fitq_gate import apply
                limit=min(len(take),128)
                ref=apply(pair[:limit],sign,down.block)
                if ref is None:
                    _bad.add(('PAIR',dev,'int8'))
                    note('fitq_pair_fallbacks')
                    return None
                expected=(*encode(head.index_select(0,take[:limit]),True),*encode(ref,True))
                if not all(torch.equal(z[:limit],r)for z,r in zip((*inputs,*hidden),expected)):
                    _bad.add(('PAIR',dev,'int8'))
                    note('fitq_pair_fallbacks')
                    logging.getLogger(__name__).warning("FITQ combined activation failed the exact-output check")
                    return None
                _paired.add(key)
            del inputs,pair
            result=grouped_encoded(hidden,expand_bank(down,ds,True),groups)
        note('fitq_expert_int8_calls')
        note('fitq_expert_int8_calls')
        note('fitq_pair_int8_calls')
        return result
    except Exception as exc:
        _disable('PAIR',dev,'int8',exc)
        return None
