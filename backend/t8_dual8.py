"""ConvRot INT4 expert projections with two signed activation planes.

Store the rounded main value and its residual in 1/256 units. Using the
same unpacked weight fragment for two tensor-core multiplications retains
much more activation information than a single INT8 plane. Defer the FP32
weight scale until after the integer sum. This changes BF16 rounding, so
callers have to opt in, even when the two planes recover x exactly.
"""
import logging

import torch

from .grouped import triton

log = logging.getLogger(__name__)
_failed_devices = set()


def supported(rows, k, n, block):
    # The largest signed sum for K=2048 is below 2**30 including
    # the 256 factor. Also bound masked elements in the final tile.
    return ((n,k) in ((4096,512),(512,2048)) and block in (32,64)
            and rows>0 and (rows+block)*max(2*k,n)<2**31)


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _encode(X,A,S,rows,K:tl.constexpr,M:tl.constexpr):
        i=tl.program_id(0)*M+tl.arange(0,M)
        off=i[:,None]*K+tl.arange(0,K)[None,:]
        x=tl.load(X+off,i[:,None]<rows,0.).to(tl.float32)
        peak=tl.maximum(tl.max(tl.abs(x),axis=1),1.e-18)
        s=peak*(1./127.)
        s=tl.exp2(tl.ceil(tl.log2(s)))
        v=x/s[:,None]
        hi=tl.floor(v+.5)
        lo=tl.clamp(tl.floor((v-hi)*256.+.5),-128.,127.)
        a,b=tl.split(tl.reshape(hi.to(tl.int8),(M,K//2,2)))
        c,d=tl.split(tl.reshape(lo.to(tl.int8),(M,K//2,2)))
        out=i[:,None]*K+tl.arange(0,K//2)[None,:]
        tl.store(A+out,a,i[:,None]<rows)
        tl.store(A+out+K//2,b,i[:,None]<rows)
        tl.store(A+out+rows*K,c,i[:,None]<rows)
        tl.store(A+out+rows*K+K//2,d,i[:,None]<rows)
        tl.store(S+i,s/256.,i<rows)

    @triton.jit
    def _gemm(A,S,W,R,Tiles,Y,nt,rows,N:tl.constexpr,K:tl.constexpr,M:tl.constexpr,
            B:tl.constexpr,C:tl.constexpr,G:tl.constexpr):
        pid=tl.program_id(0)
        band=G*(N//B)
        start=pid//band*G
        height=tl.minimum(G,nt-start)
        tile=start+(pid%band)%height
        col=(pid%band)//height
        first=tl.load(Tiles+tile*3)
        last=tl.load(Tiles+tile*3+1)
        expert=tl.load(Tiles+tile*3+2)
        row=first+tl.arange(0,M)
        n=col*B+tl.arange(0,B)
        weight=expert*N+n
        ah=tl.zeros((M,B),tl.int32)
        al=tl.zeros((M,B),tl.int32)
        for i in range(K//C):
            j=i*(C//2)+tl.arange(0,C//2)
            packed=tl.load(W+weight[:,None]*(K//2)+j[None,:]).to(tl.int32)
            e=(((packed&15)^8)-8).to(tl.int8)
            o=(packed>>4).to(tl.int8)
            off=row[:,None]*K+j[None,:]
            x0=tl.load(A+off,row[:,None]<last,0)
            x1=tl.load(A+off+K//2,row[:,None]<last,0)
            x2=tl.load(A+off+rows*K,row[:,None]<last,0)
            x3=tl.load(A+off+rows*K+K//2,row[:,None]<last,0)
            ah=tl.dot(x0,tl.trans(e),ah,out_dtype=tl.int32)
            al=tl.dot(x2,tl.trans(e),al,out_dtype=tl.int32)
            ah=tl.dot(x1,tl.trans(o),ah,out_dtype=tl.int32)
            al=tl.dot(x3,tl.trans(o),al,out_dtype=tl.int32)
        sa=tl.load(S+row,row<last,0.)
        sb=tl.load(R+weight)
        z=(ah*256+al).to(tl.float32)*(sa[:,None]*sb[None,:])
        tl.store(Y+row[:,None]*N+n[None,:],z,row[:,None]<last)


def try_project(x,q,scale,groups):
    """Dispatch only after grouped_mm_int4 has validated all layout constraints."""
    m,k=x.shape
    n=q.shape[1]
    if (triton is None or not x.is_cuda or x.device in _failed_devices
            or groups.rows!=m or not supported(m,k,n,groups.bm)):
        return None
    try:
        with torch.cuda.device(x.device):
            tiles=groups.device_table(x.device)
            a=x.new_empty((2,m,k),dtype=torch.int8)
            s=x.new_empty((m,),dtype=torch.float32)
            y=x.new_empty((m,n))
            z=4096//k
            _encode[(triton.cdiv(m,z),)](x,a,s,m,k,z,num_warps=4)
            _gemm[(len(tiles)*(n//128),)](a,s,q,scale,tiles,y,len(tiles),m,n,k,
                      groups.bm,128,128,4,num_warps=8,num_stages=3)
            return y
    except torch.cuda.OutOfMemoryError:
        return None
    except Exception as exc:
        _failed_devices.add(x.device)
        log.warning("MAGI-2 two-plane projection unavailable on %s, using BF16: %s",x.device,exc)
        return None
