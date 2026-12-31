"""Independent Sol-Attn implementation for one packed MAGI-2 GQA sequence.

Based on Li et al., arXiv:2607.24027. No expanded KV, pairwise mask or
separate LSE buffer. The exact prefix and suffix apply to both Q and KV.
"""
import logging
import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_failed = set()


def pool(k, v):
    if k.ndim != 3 or k.shape != v.shape or not len(k):
        raise ValueError("Expected matching nonempty K/V tensors")
    full, tail = divmod(len(k), 64)
    def mean(x):
        result = torch.empty((x.shape[1], full + bool(tail), x.shape[2]),
                             device=x.device, dtype=torch.bfloat16)
        if full:
            torch.mean(x[:64*full].unflatten(0,(full,64)),dim=1,out=result[:,:full].transpose(0,1))
        if tail:
            result[:,-1].copy_(x[64*full:].float().mean(0))
        return result
    keys, values = mean(k), mean(v)
    variance, center = torch.var_mean(keys.float(),dim=1,correction=0)
    return keys, values, center.contiguous(), variance.contiguous()


if triton is not None:
    @triton.jit
    def _accumulate(m, z, out, logits, v):
        next_m = tl.maximum(m,tl.max(logits,axis=1))
        adjust = tl.exp2(m-next_m)
        p = tl.exp2(logits-next_m[:,None])
        z = z*adjust + tl.sum(p,axis=1)
        out = tl.dot(p.to(v.dtype),v,out*adjust[:,None])
        return next_m,z,out

    @triton.jit
    def _sol(Q,K,V,Sink,KM,VM,Center,Variance,Out,Counts,
             N,T,First,Last,Tau, HQ:tl.constexpr, HK:tl.constexpr,
             D:tl.constexpr, RECORD:tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // HQ
        head = pid % HQ
        group = head // (HQ//HK)
        lane = tl.arange(0,64)
        d = tl.arange(0,D)
        rows = tile*64 + lane
        qo = (rows.to(tl.int64)*HQ+head)[:,None]*D+d[None,:]
        query = tl.load(Q+qo,mask=rows[:,None]<N,other=0.)
        # Moment estimates of the distribution of dot products of the
        # mean query with pooled keys (diagonal covariance approximation).
        beta:tl.constexpr = 1.4426950408889634 * (D ** -0.5)
        mean_q = tl.sum(query.to(tl.float32),axis=0)*(1./64.)
        mu = tl.load(Center+group*D+d)
        var = tl.load(Variance+group*D+d)
        threshold = beta*tl.sum(mean_q*mu,axis=0) + Tau*tl.sqrt(
            beta*beta*tl.sum(mean_q*mean_q*var,axis=0)+1.e-6)
        exact_row = (tile < First) | (tile >= Last)
        m = tl.full((64,),0.,tl.float32)+tl.load(Sink+head)*1.4426950408889634
        z = tl.full((64,),1.,tl.float32)
        out = tl.zeros((64,D),tl.float32)
        selected = 0
        col = tl.arange(0,32)
        for start in range(0,T,32):
            ids = start + col
            offsets = (group.to(tl.int64)*T+ids)[:,None]*D+d[None,:]
            kc = tl.load(KM+offsets,mask=ids[:,None]<T,other=0.)
            scores = tl.dot(query,tl.trans(kc))*beta
            proxy = tl.sum(scores,axis=0)*(1./64.)
            exact = (ids<T) & (exact_row | (ids<First) | (ids>=Last) |
                               (tl.abs(ids-tile)<=1) | (proxy > threshold))
            # Below-threshold columns stand for 64 identical key/value
            # pairs each. Mixed modality and partial blocks are always exact.
            coarse = (ids<T) & (~exact)
            if tl.sum(coarse.to(tl.int32),axis=0)>0:
                vv = tl.load(VM+offsets,mask=coarse[:,None],other=0.)
                approx = tl.where(coarse[None,:],scores+6.,-float("inf"))
                m,z,out = _accumulate(m,z,out,approx,vv)
            bits = tl.sum(tl.where(exact,1 << col,0),axis=0).to(tl.uint32)
            if RECORD:
                selected += tl.sum(exact.to(tl.int32),axis=0)
            while bits != 0:
                j = tl.inline_asm_elementwise("bfind.u32 $0, $1;", constraints="=r,r",
                      dtype=tl.int32, is_pure=True, pack=1, args=[bits])
                bits = bits ^ ((1 << j).to(tl.uint32))
                krows = (start+j)*64+lane
                kv = (krows.to(tl.int64)*HK+group)[:,None]*D+d[None,:]
                kk = tl.load(K+kv,mask=krows[:,None]<N,other=0.)
                vals = tl.load(V+kv,mask=krows[:,None]<N,other=0.)
                logits = tl.dot(query,tl.trans(kk))*beta
                logits = tl.where(krows[None,:]<N,logits,-float("inf"))
                m,z,out = _accumulate(m,z,out,logits,vals)
        tl.store(Out+qo,out/z[:,None],mask=rows[:,None]<N)
        if RECORD:
            tl.store(Counts+head*T+tile,selected)


def try_sol(q,k,v,sinks,video_rows,tau,out,protected_prefix=0,counts=None):
    if triton is None or not q.is_cuda or torch.version.hip or q.ndim!=3 or k.ndim!=3:
        return False
    n,h,d=q.shape
    g=k.shape[1]
    tiles=(n+63)//64
    if (not 0<n<2**31-64 or d!=128 or not g or h%g or not h or h*tiles>=2**31
            or k.shape!=(n,g,d) or v.shape!=k.shape or sinks.shape!=(h,) or out.shape!=q.shape
            or any(x.dtype!=torch.bfloat16 for x in (q,k,v,out)) or sinks.dtype!=torch.float32
            or not 0<=protected_prefix<=video_rows<=n or not -5.<=tau<=5.
            or any(x.device!=q.device or not x.is_contiguous() or x.requires_grad for x in (q,k,v,sinks,out))
            or torch.cuda.get_device_capability(q.device)[0]<8):
        return False
    if counts is not None and (counts.shape!=(h,tiles) or counts.dtype!=torch.int32 or
                               counts.device!=q.device or not counts.is_contiguous()):
        return False
    ptr=lambda x:x.untyped_storage().data_ptr()
    if ((ptr(q)==ptr(out) and q.data_ptr()!=out.data_ptr()) or any(ptr(x)==ptr(out) for x in (k,v,sinks))
            or (counts is not None and any(ptr(counts)==ptr(x) for x in (q,k,v,sinks,out)))):
        return False
    sig=(q.device,h,g,d,counts is not None)
    if sig in _failed:
        return False
    try:
        with torch.cuda.device(q.device):
            km,vm,mean,var=pool(k,v)
            _sol[(tiles*h,)](q,k,v,sinks,km,vm,mean,var,out,counts,
                            n,tiles,(protected_prefix+63)//64,min(video_rows//64,tiles-1),
                            float(tau),h,g,d,counts is not None,num_warps=4,num_stages=2)
        return True
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed.add(sig)
        _log.warning("Sol attention unavailable for %s. %s",sig,exc)
        return False
