"""Experimental lossless BF16 host-cache format. In-memory packets only.

The 8 sign/fraction bits are literal. Every four-bit exponent code denotes
zero, a common exponent, or a literal escape. One 32-thread warp owns each
group of 256 values. The literal tail is shared within each submatrix.
A group always checks its complete tail range before touching any literals.
"""
from functools import lru_cache
import torch

BLOCK=256
RECORD=396
MAX_RAW=96*1024**2
BASE=111
_CODE=r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
#define ALL 0xffffffffu
#define LO EXPONENT_BASE
static __device__ __forceinline__ unsigned small(unsigned exponent) {
    return !exponent? 0 : ((exponent-LO)<14 ? exponent-LO+1 : 15);
}
static __device__ __forceinline__ unsigned count_less(u32 mask, int lane) {
    return __popc(mask & ((1u<<lane)-1u));
}
extern "C" __global__ void bfpack(const u32* in,u8* packed,int* counts,int units) {
    const int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if (w>=units) return;
    const int lane=threadIdx.x&31;
    u8 *dst=packed+w*384;
    u32 *offs=(u32*)(packed+units*384);
    u8 *spill=packed+units*388;
    unsigned ex[8],code[8],masks[8];
    int size=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        const int j=i*32+lane;
        u32 v=in[w*128+j];
        u32 low=(v&0x007f007fu)|((v>>8)&0x00800080u);
        ((u16*)dst)[j]=(u16)((low&255)|(low>>8));
        #pragma unroll
        for(int t=0;t<2;++t){
            int k=2*i+t;
            ex[k]=(v>>(7+16*t))&255u;
            code[k]=small(ex[k]);
            masks[k]=__ballot_sync(ALL,code[k]==15);
            size+=__popc(masks[k]);
        }
        dst[256+j]=code[i*2]|(code[i*2+1]<<4);
    }
    u32 offset=0;
    if(lane==0) {
        if(size) offset=(u32)atomicAdd(counts,size);
        offs[w]=offset;
    }
    offset=__shfl_sync(ALL,offset,0);
    if(offset+size>(u32)units*8u) {
        if(lane==0) atomicExch(counts+1,1);
        return;
    }
    #pragma unroll
    for(int k=0;k<8;++k){
        if(code[k]==15)spill[offset+count_less(masks[k],lane)]=ex[k];
        offset+=__popc(masks[k]);
    }
}
extern "C" __global__ void bfunpack(const u8* packed,u32* out,int* error,int units,int start,int count){
    const int d=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(d>=count) return;
    int w=d+start;
    const int lane=threadIdx.x&31;
    const u8 *src=packed+w*384;
    const u8 *spill=packed+units*388;
    u32 offset=((const u32*)(packed+units*384))[w];
    u32 mask[8],e[8],literal[4];
    unsigned n=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        const int j=i*32+lane;
        literal[i]=((const u16*)src)[j];
        u32 v=src[256+j];
        #pragma unroll
        for(int t=0;t<2;++t){
            int k=i*2+t;
            e[k]=(v>>(4*t))&15;
            mask[k]=__ballot_sync(ALL,e[k]==15);
            n+=__popc(mask[k]);
        }
    }
    if(offset>(u32)units*8u || n>(u32)units*8u-offset) {
        if(lane==0)atomicExch(error,1);
        return;
    }
    #pragma unroll
    for(int k=0;k<8;++k){
        u32 c=e[k];
        e[k]=c==15 ? spill[offset+count_less(mask[k],lane)] : (c ? c+LO-1 : 0);
        offset+=__popc(mask[k]);
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        u32 v=literal[i];
        u32 s=(v&255)|((v&65280)<<8);
        out[d*128+i*32+lane]=(s&0x007f007fu)|((s&0x00800080u)<<8)|(e[2*i]<<7)|(e[2*i+1]<<23);
    }
}
"""

@lru_cache(maxsize=16)
def kernel(name,device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(_CODE.replace('EXPONENT_BASE',str(BASE)),name)

def _call(name,device,units,args):
    kernel(name,device)(grid=((units+7)//8,1,1),block=(256,1,1),
                        args=args,stream=torch.cuda.current_stream(device))

def valid(t,dtype):
    return (t.is_cuda and t.dtype==dtype and t.is_contiguous() and t.numel()>0
            and t.data_ptr()%4==0)

def size(elements):
    if type(elements)is not int or elements<=0 or elements%BLOCK:
        raise ValueError('Expected a nonempty whole number of BF16 groups')
    return (elements//BLOCK)*RECORD

def encode(x):
    if (not valid(x,torch.bfloat16)or x.nbytes>MAX_RAW or x.numel()%BLOCK):
        raise ValueError('Expected contiguous CUDA bfloat16 groups, <= 96 MiB')
    units=x.numel()//BLOCK
    counts=torch.zeros(2,dtype=torch.int32,device=x.device)
    y=torch.zeros(size(x.numel()),device=x.device,dtype=torch.uint8)
    _call('bfpack',x.device,units,[x,y,counts,units])
    if counts[1].item():return None
    return y

def decode(data,out,error,first=0):
    if (not valid(data,torch.uint8)or data.numel()%RECORD or
            not valid(out,torch.bfloat16)or out.numel()%BLOCK or
            not valid(error,torch.int32)or error.numel()!=1 or
            not data.device==out.device==error.device or
            type(first)is not int or first<0 or first%BLOCK or
            data.numel()//RECORD*BLOCK*2>MAX_RAW or
            first+out.numel()>data.numel()//RECORD*BLOCK or
            len({v.untyped_storage().data_ptr()for v in (data,out,error)})!=3):
        raise ValueError('Invalid or overlapping BF16 cache buffers')
    units=data.numel()//RECORD
    n=out.numel()//BLOCK
    _call('bfunpack',out.device,n,[data,out,error,units,first//BLOCK,n])

def verified(x):
    packed=encode(x)
    if packed is None:return None
    cpu=packed.cpu()
    del packed
    result=torch.empty_like(x)
    error=torch.zeros(1,device=x.device,dtype=torch.int32)
    decode(cpu.to(x.device),result,error)
    if error.item() or not torch.equal(x.view(torch.int16),result.view(torch.int16)):
        raise RuntimeError('MAGI-2 lossless BF16 memory cache verification failed')
    return cpu
