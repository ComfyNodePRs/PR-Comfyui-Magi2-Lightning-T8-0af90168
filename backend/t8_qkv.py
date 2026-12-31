"""Fused MAGI-2 Q/K RMS, 96-channel rotary, V placement and gated gather.

The input projection already includes any LoRA. Output-projection adapters
continue to consume the same gated values as the unmodified path.
"""
import logging
import os
import torch
from . import magi2
from .t8_checked_fusion import enabled
from .t8_int4 import record_fused_op

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_verified = set()
_unavailable = set()


if triton is not None:
    @triton.jit
    def _sum128(x,M:tl.constexpr,ORDER:tl.constexpr):
        sq=x*x
        if ORDER==0:
            return tl.sum(sq,axis=1)
        else:
            # Four successive float32 adds in a lane, then the warp tree.
            ac,bd=tl.split(tl.reshape(sq,(M,32,2,2)))
            a,c=tl.split(ac)
            b,d=tl.split(bd)
            part=((a+b)+c)+d
            if ORDER==1:
                return tl.sum(part,axis=1)
            else:
                h,l=tl.split(tl.permute(tl.reshape(part,(M,2,16)),(0,2,1)))
                q,r=tl.split(tl.permute(tl.reshape(h+l,(M,2,8)),(0,2,1)))
                u,v=tl.split(tl.permute(tl.reshape(q+r,(M,2,4)),(0,2,1)))
                f,g=tl.split(tl.permute(tl.reshape(u+v,(M,2,2)),(0,2,1)))
                i,j=tl.split(f+g)
                return i+j

    @triton.jit
    def _merge(Raw,QW,KW,Rope,Perm,Q,K,V,Inv,offset,
               H:tl.constexpr,G:tl.constexpr,D:tl.constexpr,P:tl.constexpr,M:tl.constexpr,
               ORDER:tl.constexpr,IDENTITY:tl.constexpr,REG:tl.constexpr):
        pid=tl.program_id(0)
        row=pid//((H+G)//M)
        head=pid%((H+G)//M)*M
        pos=(offset+row).to(tl.int64)
        if not IDENTITY:
            pos=tl.load(Perm+pos).to(tl.int64)
        h=head+tl.arange(0,M)
        d=tl.arange(0,D)
        ix=Raw+(row*(H+2*G)+h[:,None])*D
        x=tl.load(ix+d[None,:]).to(tl.float32)
        if ORDER==3:
            inv=tl.load(Inv+row*(H+G)+h)
        else:
            inv=tl.rsqrt(_sum128(x,M,ORDER)*(1./128.)+1.e-6)
        w=tl.where(head<H,tl.load(QW+d),tl.load(KW+d)).to(tl.float32)
        y=(x*inv[:,None])*w[None,:]
        j=tl.where(d<P,d+P,d-P)
        if REG:
            alt=tl.gather(y,j[None,:]+tl.full((M,1),0,tl.int32),axis=1)
        else:
            z=tl.load(ix+j[None,:]).to(tl.float32)
            zw=tl.where(head<H,tl.load(QW+j),tl.load(KW+j)).to(tl.float32)
            alt=(z*inv[:,None])*zw[None,:]
        u=tl.where(d>=2*P,0,tl.where(d<P,d,d-P))
        rot=Rope+pos*(2*P)+u
        sn=tl.load(rot).to(tl.float32)
        cs=tl.load(rot+P).to(tl.float32)
        value=tl.where(d[None,:]<P,y*cs[None,:]-alt*sn[None,:],y*cs[None,:]+alt*sn[None,:])
        out=tl.where(d[None,:]<2*P,value,y)
        if head<H:
            tl.store(Q+(pos*H+h[:,None])*D+d[None,:],out)
        else:
            offset_k=(pos*G+(h[:,None]-H))*D+d[None,:]
            tl.store(K+offset_k,out)
            vs=tl.load(ix+G*D+d[None,:])
            tl.store(V+offset_k,vs)

    @triton.jit
    def _gate(Att,Gates,Perm,Y,offset,H:tl.constexpr,D:tl.constexpr,M:tl.constexpr,IDENTITY:tl.constexpr):
        pid=tl.program_id(0)
        row=pid//(H//M)
        h=pid%(H//M)*M+tl.arange(0,M)
        d=tl.arange(0,D)
        pos=(offset+row).to(tl.int64)
        if not IDENTITY:
            pos=tl.load(Perm+pos).to(tl.int64)
        gate=tl.load(Gates+(offset+row)*H+h)
        a=tl.load(Att+(pos*H+h[:,None])*D+d[None,:])
        tl.store(Y+(row*H+h[:,None])*D+d[None,:],a.to(tl.float32)*gate[:,None])


def supported(x, heads, kv_heads, head_dim):
    return (triton is not None and x.is_cuda and torch.version.hip is None
            and (heads, kv_heads, head_dim) == (64, 8, 128) and x.dtype == torch.bfloat16
            and enabled("MAGI2_T8_QKV", x.device, triton))


def _reject(op, device, why):
    if (op,device) not in _unavailable:
        _log.warning("MAGI-2 %s fusion disabled on %s. %s", op, device, why)
        _unavailable.add((op, device))


def _permutation(perm, device, total):
    return (perm.device == device and perm.dtype in (torch.int32, torch.int64)
            and perm.shape == (total,) and perm.is_contiguous())


def _scale(layer, kind, sizes, rows):
    n = layer.num_modality
    if (layer.eps != 1.e-6 or layer.out_dtype != torch.float32
            or layer.weight.numel() != 128*n or not layer.weight.is_contiguous()
            or (n != 1 and (kind >= n or len(sizes) != n or sizes[kind] != rows))):
        return None
    return layer.weight.view(n, 128)[kind if n > 1 else 0]


def _check_merge(raw, qw, kw, rope, perm, q, k, v, start, identity):
    rows = min(len(raw), 128)
    sl = slice(start, start + rows)
    pos = sl if identity else perm[sl]
    qr, kr, vr = raw[:rows].split((8192, 1024, 1024), dim=1)
    coord = rope[pos]
    for x, weight, result in ((qr, qw, q), (kr, kw, k)):
        normalized = magi2.rms_norm(x.view(rows, -1, 128), weight, [rows], 1.e-6, torch.float32)
        if not torch.equal(magi2.apply_rope(normalized, coord), result[pos]):
            return False
    return torch.equal(vr.view(rows, 8, 128), v[pos])


def try_merge(raw, layer, kind, sizes, rope, perm, q, k, v, start, identity):
    dev = raw.device
    total = len(q)
    n = len(raw)
    if (("qkv", dev) in _unavailable or not raw.is_cuda or triton is None
            or raw.ndim != 2 or raw.size(1) != 10240 or n<1 or start<0 or start+n>total
            or n>65536 or raw.dtype != torch.bfloat16
            or q.shape != (total,64,128) or k.shape != (total,8,128) or v.shape != k.shape
            or any(x.dtype != raw.dtype for x in (q,k,v)) or rope.shape != (total,96)
            or rope.dtype != torch.float32 or not _permutation(perm,dev,total)):
        return False
    qw = _scale(layer.q_norm, kind, sizes, n)
    kw = _scale(layer.k_norm, kind, sizes, n)
    if (qw is None or kw is None or any(x.device != dev or not x.is_contiguous()
                                       for x in (raw,qw,kw,rope,q,k,v))):
        return False
    try:
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return False
            order = 3 if os.getenv("MAGI2_T8_QKV") == "torch_rms" else 2
            key = ("qkv", dev, order, identity, qw.dtype, kw.dtype, n, perm.dtype,
                   torch.are_deterministic_algorithms_enabled())
            inv = raw
            if order == 3:
                dense = raw[:, :9216].float().reshape(-1, 128)
                inv = dense.square_().mean(1).add_(1.e-6).rsqrt_()
            _merge[(n*9,)](raw,qw,kw,rope,perm,q,k,v,inv,start,64,8,128,48,8,order,
                           identity,False,num_warps=4,enable_fp_fusion=False)
            if key not in _verified:
                if not _check_merge(raw,qw,kw,rope,perm,q,k,v,start,identity):
                    _reject("qkv", dev, "The output did not match the torch reference.")
                    return False
                _verified.add(key)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _reject("qkv", dev, exc)
        return False
    record_fused_op("qkv_merge")
    return True


def try_gate(attended, gates, perm, sl, identity):
    dev = attended.device
    total = len(attended)
    n = sl.stop - sl.start
    if (("gate",dev) in _unavailable or not attended.is_cuda or triton is None
            or n<1 or n>65536 or sl.start<0 or sl.stop>total
            or attended.shape!=(total,64,128) or attended.dtype!=torch.bfloat16
            or gates.shape!=(total,64) or gates.dtype!=torch.float32 or gates.device!=dev
            or not attended.is_contiguous() or not gates.is_contiguous()
            or not _permutation(perm,dev,total)):
        return None
    try:
        with torch.cuda.device(dev):
            if torch.cuda.is_current_stream_capturing():
                return None
            out = attended.new_empty(n,8192)
            _gate[(n*8,)](attended,gates,perm,out,sl.start,64,128,8,identity,num_warps=4)
            key = ("gate",dev,identity,n,perm.dtype)
            if key not in _verified:
                sample = slice(sl.start,sl.start+min(n,128))
                pos = sample if identity else perm[sample]
                reference = (attended[pos].float()*gates[sample,:,None]).flatten(1).bfloat16()
                if not torch.equal(out[:len(reference)], reference):
                    _reject("gate",dev,"The output did not match the torch reference.")
                    return None
                _verified.add(key)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _reject("gate",dev,exc)
        return None
    record_fused_op("qkv_gate")
    return out
