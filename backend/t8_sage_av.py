"""Sage-style GQA with MAGI-2 sound, text and first-frame protection.

Video-only Q and K get one INT8 scale per token and head. A local query
center a and the mean key b are removed before quantizing. In logit units,

    Q Kᵀ = (Q-a)(K-b)ᵀ + a Kᵀ + (Q-a)bᵀ .

The last term is constant along each row. Move the sink by its negative,
then undo this shift before merging original-precision context keys. A
small matrix product supplies the middle term. The full attention matrix
is never allocated. Exact queries are evaluated separately before writing Q.
"""
from __future__ import annotations

import logging
import torch

from . import attention, t8_sage_rows as fine
from .grouped import triton

log = logging.getLogger(__name__)
_failed = set()
_MAX_ADJUST = 384 * 1024**2

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _residual(X,Center,Mean,Ints,Norm,Initial,L,P,R,H:tl.constexpr,G:tl.constexpr,D:tl.constexpr):
        i=tl.program_id(0)
        h=tl.program_id(1)
        row=i*128+tl.arange(0,128)
        col=tl.arange(0,D)
        x=tl.load(X+(row*H+h)[:,None]*D+col[None,:],row[:,None]<L,0.).to(tl.float32)
        c=tl.load(Center+((i*128//R)*H+h)*D+col).to(tl.float32)
        v=(x-c[None,:])*(1.4426950408889634*D**-.5)
        b=tl.load(Mean+(h//(H//G))*D+col).to(tl.float32)
        shift=tl.sum(v*b[None,:],axis=1)
        tl.store(Initial+h*P+row,shift)
        amp=tl.maximum(tl.max(tl.abs(v),1)*(1./127.),1.e-30)
        z=v/amp[:,None]
        tl.store(Norm+h*P+row,amp)
        tl.store(Ints+(h*P+row)[:,None]*D+col[None,:],(z+tl.where(z>=0.,.5,-.5)).to(tl.int8))


    @triton.jit
    def _mix(Q, K, V, Qscale, Kscale, Initial, Adjust, Qraw, Kraw, Vraw, Sink, Out,
             start, length, padded, extra, gap_start, R, T, query_len, query_pad,
             H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
             M: tl.constexpr, B: tl.constexpr, WINDOW: tl.constexpr):
        pid = tl.program_id(0)
        t = (pid//(H//G))%(query_pad//M)
        h = pid//((H//G)*(query_pad//M))*(H//G)+pid%(H//G)
        g = h//(H//G)
        u = t*M+tl.arange(0,M)
        d = tl.arange(0,D)
        q = tl.load(Q+(h*query_pad+u)[:,None]*D+d[None,:])
        qs = tl.load(Qscale+h*query_pad+u)
        shift = tl.load(Initial+h*query_pad+u)
        peak = tl.load(Sink+h).to(tl.float32)*1.4426950408889634 - shift
        total = tl.full((M,),1.,tl.float32)
        acc = tl.zeros((M,D),tl.float32)
        for block in range(0,tl.cdiv(length,B)):
            a = block*B+tl.arange(0,B)
            offsets = (g*padded+a)[:,None]*D+d[None,:]
            k = tl.load(K+offsets)
            ks = tl.load(Kscale+g*padded+a)
            dot = tl.dot(q,tl.trans(k),out_dtype=tl.int32).to(tl.float32)*(qs[:,None]*ks[None,:])
            correction = tl.load(Adjust+(h*T+t*M//R)*length+a,a<length,0.)
            dot = dot + correction[None,:]*(1.4426950408889634*D**-0.5)
            dot = tl.where(a[None,:]<length,dot,-float('inf'))
            high = tl.maximum(peak,tl.max(dot,axis=1))
            decay = tl.exp2(peak-high)
            prob = tl.exp2(dot-high[:,None])
            total = total*decay+tl.sum(prob,axis=1)
            values = tl.load(V+offsets)
            weighted = tl.dot(prob.to(tl.float16),values,out_dtype=tl.float16)
            acc = acc*decay[:,None]+weighted
            peak = high
        # Reverse centering once before including any non-video columns.
        peak = peak + shift
        if WINDOW:
            raw_row = u
        else:
            raw_row = u + start + tl.where(u>=gap_start,extra-start,0)
        target = (raw_row*H+h)[:,None]*D+d[None,:]
        original = tl.load(Qraw+target,u[:,None]<query_len,0.)
        for block in range(0,tl.cdiv(extra,B)):
            col = block*B+tl.arange(0,B)
            row = tl.where(col<start,col,col+gap_start)
            loc = (row*G+g)[:,None]*D+d[None,:]
            rawk = tl.load(Kraw+loc,col[:,None]<extra,0.)
            rawv = tl.load(Vraw+loc,col[:,None]<extra,0.)
            logits = tl.dot(original,tl.trans(rawk))*(1.4426950408889634*D**-0.5)
            logits = tl.where(col[None,:]<extra,logits,-float('inf'))
            high2 = tl.maximum(peak,tl.max(logits,axis=1))
            decay2 = tl.exp2(peak-high2)
            prob2 = tl.exp2(logits-high2[:,None])
            total = total*decay2+tl.sum(prob2,axis=1)
            acc = acc*decay2[:,None]+tl.dot(prob2.to(tl.bfloat16),rawv)
            peak = high2
        tl.store(Out+target,acc/total[:,None],u[:,None]<query_len)




def _layout(rows, h, g, d, video, prefix, aux):
    """Two visual intervals. The audio and text interval follows generated video."""
    if (not 0 <= prefix < video <= rows or not 0 <= aux <= rows-video or
            rows*h*d >= 2**31):
        return None
    n = rows-prefix-aux
    p = fine._padded(n,h,g,d)
    if not p:
        return None
    width = 128
    while True:
        t = (n+width-1)//width
        adjust = 4*h*t*n
        if adjust <= _MAX_ADJUST:
            break
        if t <= 1:
            return None
        width *= 2
    compact = 2*n*(h+g)*d if video+aux < rows else 0
    # Packed Q, K, V and their scales. Temporary, non-quantized query and
    # key intervals are freed before allocating the center correction.
    fixed = p*((h+3*g)*d+4*(2*h+g)) + 4*g*d + 2*(aux+prefix)*h*d
    peak = fixed + max(compact,adjust + (2*n*g*d if compact else 0)) + 8*t*h*d
    if peak > fine._MAX_SCRATCH:
        return None
    return n,p,width,t,peak


def _centers(x,width):
    n,tail = divmod(len(x),width)
    if not n:
        return x.mean(0,keepdim=True)
    mean = x[:n*width].view(n,width,*x.shape[1:]).mean(1)
    if tail:
        mean = torch.cat((mean,x[n*width:].mean(0,keepdim=True)))
    return mean


def _cross(q,k,v,s,dst):
    # Do not concatenate the prefix and audio/text queries. Each may have
    # its own shape, and the original K/V sequences are always contiguous.
    for name,grouped,efficient,cudnn in (
        ("_scaled_dot_product_cudnn_attention",True,False,True),
        ("_scaled_dot_product_flash_attention",True,False,False),
        ("_scaled_dot_product_efficient_attention",False,True,False)):
        op = getattr(torch.ops.aten,name,None)
        if op is not None and attention._fused(q,k,v,s,dst,op,grouped=grouped,efficient=efficient,cudnn=cudnn):
            return
    attention._tiled(q,k,v,s,dst)


def _pack_keys(k,mean,s,ki,ks,rotation):
    if rotation:
        from .t8_sage_hadamard import encode
        encode(k,mean,ki,ks)
    else:
        g,p,d=ki.shape
        fine._encode[(p//64,g)](k,mean,s,ki,ks,ks,len(k),p,g,g,d,64,False,num_warps=4)


def _pack_queries(q,center,mean,qi,qs,shift,width,rotation):
    if rotation:
        from .t8_sage_hadamard import encode
        encode(q,mean,qi,qs,center=center,width=width,shift=shift)
    else:
        h,p,d=qi.shape
        _residual[(p//128,h)](q,center,mean,qi,qs,shift,len(q),p,width,h,len(mean),d,num_warps=4)


def _run(q,k,v,s,out,video,prefix,aux,layout,*,rotation=False):
    n,p,r,t,_ = layout
    h,d = q.shape[1:]
    g = k.size(1)
    def visual(x):
        if video+aux==len(q):
            return x[prefix:video]
        return torch.cat((x[prefix:video],x[video+aux:]))
    keep = q.new_empty(aux+prefix,h,d)
    if prefix:
        _cross(q[:prefix],k,v,s,keep[:prefix])
    if aux:
        _cross(q[video:video+aux],k,v,s,keep[prefix:])
    qi = q.new_empty((h,p,d),dtype=torch.int8)
    ki = q.new_empty((g,p,d),dtype=torch.int8)
    qs = q.new_empty((h,p),dtype=torch.float32)
    ks = q.new_empty((g,p),dtype=torch.float32)
    shift = torch.empty_like(qs)
    values = q.new_empty((g,p,d),dtype=torch.float16)
    fine._values[(p//64,g)](visual(v),values,n,p,g,d,num_warps=4)
    kr = visual(k)
    mean = kr.mean(dim=0)
    _pack_keys(kr,mean,s,ki,ks,rotation)
    qr = visual(q)
    center = _centers(qr,r)
    _pack_queries(qr,center,mean,qi,qs,shift,r,rotation)
    del qr
    left = center.transpose(0,1).reshape(g,h//g*t,d)
    adjust = torch.bmm(left,kr.permute(1,2,0),out_dtype=torch.float32)
    del kr,left
    if not adjust.is_contiguous():
        raise RuntimeError("Non-contiguous MAGI-2 attention correction")
    _mix[(p//128*h,)](qi,ki,values,qs,ks,shift,adjust,q,k,v,s,out,prefix,n,p,
                        aux+prefix,video-prefix,r,t,n,p,h,g,d,128,64,False,num_warps=8,num_stages=3)
    if prefix:
        out[:prefix].copy_(keep[:prefix])
    if aux:
        out[video:video+aux].copy_(keep[prefix:])


# A visual row always attends to the full K/V sequence. Only Q, the
# center correction and the output are window-local. Contiguous input
# windows also make partial recovery safe when the destination is Q.
def _window_layout(rows,h,g,d,video,prefix,aux,*,limit=8192,center=256):
    if (not 0 <= prefix < video <= rows or not 0 <= aux <= rows-video or
            not 0 < g <= h <= 65535 or h%g or d not in (64,128) or
            (rows+127)*h*d>=2**31 or limit<128 or center<128 or center%128):
        return None
    n = rows-prefix-aux
    p = (n+127)//128*128
    # K8, K scales, FP16 V, mean and a contiguous BF16 visual key bank
    # if reference frames follow a non-visual interval. The V and K
    # compactions are never live together.
    join = n*g*d*2 if aux and video+aux<rows else 0
    fixed = p*g*(3*d+4)+join+4*g*d
    span = min(limit//128*128,p)
    while span>=128:
        t = (span+center-1)//center
        adjust = 4*h*t*n
        # Q8 with scale and shift, BF16 output, centers and permutations.
        visual = span*h*(3*d+8)+8*t*h*d+adjust
        # The cross attention helper uses shorter chunks internally.
        peak = fixed+max(visual,2*span*h*d+160*1024**2)
        if adjust<=_MAX_ADJUST and peak<=fine._MAX_SCRATCH:
            return n,p,center,span,peak
        span = span//256*128
    return None


def _choose_layout(rows,h,g,d,video,prefix,aux,*,rotation=False):
    args=rows,h,g,d,video,prefix,aux
    layout=_layout(*args)
    # Retain short query centers for the rotated residuals. Splitting Q
    # keeps the center correction small while every query sees all K/V.
    # For very large jobs keep the wider centers and fewer launches.
    if rotation and (layout is None or layout[2]>128):
        tight=_window_layout(*args,center=128,limit=4096)
        if tight and tight[3]>=2048:
            return None,tight
        wide=_window_layout(*args)
        if wide:
            return None,wide
    return layout,None if layout else _window_layout(*args)


def _windows(rows,video,prefix,aux,span):
    for a,b,visual in ((0,prefix,False),(prefix,video,True),
                        (video,video+aux,False),(video+aux,rows,True)):
        for i in range(a,b,span):
            yield i,min(i+span,b),visual


def _keys(k,v,s,video,prefix,aux,layout,*,rotation=False):
    n,p,_,_,_ = layout
    g,d = k.shape[1:]
    def visual(x):
        if not aux or video+aux==len(x):
            return x[prefix:prefix+n]
        return torch.cat((x[prefix:video],x[video+aux:]))
    ki = k.new_empty((g,p,d),dtype=torch.int8)
    ks = k.new_empty((g,p),dtype=torch.float32)
    values = k.new_empty((g,p,d),dtype=torch.float16)
    fine._values[(p//64,g)](visual(v),values,n,p,g,d,num_warps=4)
    kr = visual(k)
    mean = kr.mean(dim=0)
    # The query shift is unused on the K specialization.
    _pack_keys(kr,mean,s,ki,ks,rotation)
    return kr,mean,ki,ks,values


def _visual_window(q,k,v,s,buffer,video,prefix,aux,layout,packed,*,rotation=False):
    n,p,r,_,_ = layout
    rows,h,d = q.shape
    g = k.size(1)
    qp = (rows+127)//128*128
    t = (rows+r-1)//r
    kr,mean,ki,ks,values = packed
    qi = q.new_empty((h,qp,d),dtype=torch.int8)
    qs = q.new_empty((h,qp),dtype=torch.float32)
    shift = torch.empty_like(qs)
    center = _centers(q,r)
    _pack_queries(q,center,mean,qi,qs,shift,r,rotation)
    left = center.transpose(0,1).reshape(g,h//g*t,d)
    adjust = torch.bmm(left,kr.permute(1,2,0),out_dtype=torch.float32)
    if not adjust.is_contiguous():
        raise RuntimeError("Non-contiguous MAGI-2 attention correction")
    _mix[(qp//128*h,)](qi,ki,values,qs,ks,shift,adjust,q,k,v,s,buffer,
                        prefix,n,p,aux+prefix,video-prefix,r,t,rows,qp,
                        h,g,d,128,64,True,num_warps=8,num_stages=3)


class _IncompleteWindows(RuntimeError):
    """A global retry would consume partially overwritten Q."""


def _run_windows(q,k,v,s,out,video,prefix,aux,layout,stats=None,*,rotation=False):
    span=layout[3]
    opts={"rotation":True} if rotation else {}
    packed=_keys(k,v,s,video,prefix,aux,layout,**opts)
    tmp=q.new_empty(span,*q.shape[1:])
    done=slices=0
    try:
        for start,end,visual in _windows(len(q),video,prefix,aux,span):
            dst=tmp[:end-start]
            if visual:
                _visual_window(q[start:end],k,v,s,dst,video,prefix,aux,layout,packed,**opts)
                slices+=1
            else:
                _cross(q[start:end],k,v,s,dst)
            out[start:end].copy_(dst)
            done=end
    except Exception as error:
        if not done:
            raise
        log.warning("MAGI-2 switched to dense attention at query row %d: %s",done,error)
    # No failed-kernel traceback or packed K/V should retain allocation
    # references while the dense fallback recomputes the untouched tail.
    del packed
    if done<len(q):
        try:
            size=min(1024,span)
            for start in range(done,len(q),size):
                end=min(start+size,len(q))
                dst=tmp[:end-start]
                _cross(q[start:end],k,v,s,dst)
                out[start:end].copy_(dst)
        except Exception as error:
            raise _IncompleteWindows("MAGI-2 could not complete a partially written query batch") from error
    if stats is not None:
        for key,value in (("sage_av_window_calls",1),("sage_av_visual_windows",slices),
                          ("sage_av_dense_tail_rows",len(q)-done)):
            stats[key]=stats.get(key,0)+value


@torch.inference_mode()
def try_av(q,k,v,sinks,out,video,prefix=0,aux=None,*,stats=None,rotation=False):
    failed_key=(q.device,"hadamard") if rotation else q.device
    if (triton is None or not q.is_cuda or torch.version.hip or q.dtype!=torch.bfloat16
            or failed_key in _failed or not fine._compatible(q,k,v,sinks,out,windowed=True)
            or torch.cuda.get_device_capability(q.device)[0]<8):
        return False
    # In the absence of the modality interval, protect all reference queries.
    if aux is None:
        aux = len(q)-video
    description=(len(q),q.size(1),k.size(1),q.size(2),video,prefix,aux)
    layout,windows = _choose_layout(*description,rotation=rotation)
    if not (layout or windows):
        return False
    with torch.cuda.device(q.device), torch.autocast("cuda",enabled=False):
        try:
            opts={"rotation":True} if rotation else {}
            if windows:
                _run_windows(q,k,v,sinks.float().contiguous(),out,video,prefix,aux,windows,stats,**opts)
            else:
                _run(q,k,v,sinks.float().contiguous(),out,video,prefix,aux,layout,**opts)
        except _IncompleteWindows:
            raise
        except torch.cuda.OutOfMemoryError:
            return False
        except Exception as exc:
            _failed.add(failed_key)
            log.warning("MAGI-2 audio-protected attention unavailable on %s: %s",q.device,exc)
            return False
    return True
