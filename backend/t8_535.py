"""MAGI-2 SwiGLU-535 mixed-width expert matrices.

The byte layout is documented by mesmerlord/ComfyUI-MAGI2Wrapper at
175bce2722ab664a96a5e7b2738b27c24d9c2ac0. Keep the signed codebooks
shared across the whole bank. Never treat the high-bit plane as INT4.
"""
import torch

PAIR = "swiglu_53_convrot"
DOWN = "lm5_bp_convrot"
PARTS = {PAIR: ("weight_scale","weight_lut5","weight_lut3"),
         DOWN: ("weight_hi","weight_scale","weight_lut5")}


def arguments(fmt, data):
    if fmt not in PARTS or len(data)!=4:
        return None
    q = data[0]
    if q.ndim not in (2,3) or q.dtype != torch.uint8 or min(q.shape)<1:
        return None
    if fmt == PAIR:
        scale,gate,up = data[1:]
        if (scale.shape != (*q.shape[:-2],2*q.shape[-2]) or scale.dtype != torch.float32
                or gate.shape != (32,) or up.shape != (8,) or gate.dtype != torch.int8
                or up.dtype != torch.int8):
            return None
        return scale,gate,up
    high,scale,table = data[1:]
    if (q.shape[-1]%4 or high.shape!=(*q.shape[:-1],q.shape[-1]//4)
            or high.dtype!=torch.uint8 or scale.dtype!=torch.float32
            or scale.shape!=q.shape[:-1] or table.shape!=(32,) or table.dtype!=torch.int8):
        return None
    return scale,high,table


def shape(fmt, q):
    if fmt==PAIR:
        return (*q.shape[:-2],2*q.shape[-2],q.shape[-1])
    return (*q.shape[:-1],q.shape[-1]*2)


def decode(fmt, data):
    """Bound transient lookup indices even for a large CPU bank."""
    args = arguments(fmt,data)
    if args is None:
        raise ValueError(f"Invalid MAGI-2 SwiGLU-535 parts for {fmt}")
    q = data[0]
    scale,a,b = args
    target = shape(fmt,q)
    out = q.new_empty(target,dtype=torch.bfloat16)
    k = q.shape[-1]
    step = max(1,1048576//k)
    if fmt==PAIR:
        width = q.shape[-2]
        gate,up = out.reshape(-1,2,width,k).unbind(1)
        sg,su = scale.reshape(-1,2,width).unbind(1)
        for i,bank in enumerate(q.reshape(-1,width,k)):
            for j in range(0,width,step):
                r = slice(j,j+step)
                x = bank[r]
                gate[i,r].copy_(a[(x&31).long()].float()*sg[i,r,None])
                up[i,r].copy_(b[(x>>5).long()].float()*su[i,r,None])
    else:
        hi = a.reshape(-1,k//4)
        shifts = torch.arange(8,device=q.device,dtype=torch.uint8)
        source,dest = q.reshape(-1,k),out.reshape(-1,k*2)
        scales = scale.reshape(-1,1)
        for j in range(0,len(source),step):
            r = slice(j,j+step)
            x = source[r]
            codes = torch.stack((x&15,x>>4),-1).reshape(-1,2*k)
            top = ((hi[r,:,None]>>shifts)&1).reshape_as(codes)
            codes.bitwise_or_(top<<4)
            dest[r].copy_(b[codes.long()].float()*scales[r])
    return out
