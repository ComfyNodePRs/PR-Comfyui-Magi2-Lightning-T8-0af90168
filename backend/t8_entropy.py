"""Optional lossless byte codec for ConvRot expert matrices.

Independent fixed-size blocks, 32 parallel range-ANS states and one interleaved
renormalization stream. The initial model is fixed, no calibration weights
or low-bit rounding. A block that would grow is stored verbatim.
"""
from functools import lru_cache
import torch

FREQ = (49,43,31,16,8,3,1,1,1,1,1,3,8,16,31,43)
RAW = 16384
SCRATCH = RAW*2 + 128
THREADS = 256

_CODE = r"""
typedef unsigned int u32;
typedef unsigned char u8;
__device__ const u32 F[16] = {FREQ_TABLE};
__device__ const u32 DEC[256] = {DECODE_TABLE};
#define FULL 0xffffffffu
#define BS RAW_BYTES
#define STEP SCRATCH_BYTES
static __device__ __forceinline__ u32 rank_in(u32 bits, int lane) {
    return __popc(bits & ((1u<<lane)-1u));
}
extern "C" __global__ void enc(const u8 *src, u8 *scratch, int *sizes, int *tails, int blocks) {
    int lane = threadIdx.x % 32;
    int wid = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (wid >= blocks) return;
    const u8 *raw = src + wid*BS;
    u8 *out = scratch + wid*STEP;
    u32 state = 1u<<16;
    int cur = STEP;
    #pragma unroll 2
    for(int i=BS/32-1;i>=0;--i){
        u32 pair=raw[i*32+lane];
        #pragma unroll
        for(int half=1;half>=0;--half) {
            u32 val=(pair>>(4*half))&15u;
            u32 code=F[val], freq=code>>8;
            bool renorm = state >= (freq<<16);
            u32 ballot=__ballot_sync(FULL, renorm);
            cur -= __popc(ballot);
            if(renorm) out[cur+rank_in(ballot,lane)] = state & 255u;
            if(renorm) state >>= 8;
            u32 q=state/freq;
            state=(q<<8)+(state-q*freq)+(code&255u);
        }
    }
    ((u32*)out)[lane]=state;
    if(lane==0) {
        int len=(128+STEP-cur+3)&~3;
        sizes[wid]=len>=BS ? BS:len;
        tails[wid]=cur;
    }
}
extern "C" __global__ void pack(const u8 *src, const u8 *scratch, const int *tails,
                                 const int *offsets, u8 *dst, int blocks) {
    int g=blockIdx.x;
    if(g>=blocks) return;
    int offset=offsets[g], len=offsets[g+1]-offset;
    const u8 *block=scratch+g*STEP;
    u8 *out=dst+offset;
    if(len==BS) {
        for(int i=threadIdx.x; i<BS/4; i+=blockDim.x)
            ((u32*)out)[i]=((const u32*)(src+g*BS))[i];
        return;
    }
    for(int i=threadIdx.x; i<128; i+=blockDim.x) out[i]=block[i];
    int tail=tails[g];
    for(int j=128+threadIdx.x;j<len;j+=blockDim.x) {
        int k=tail+j-128;
        out[j]=k<STEP ? block[k] : 0;
    }
}
extern "C" __global__ void dec(const u8 *src, const int *offsets, u8 *raw,
                                int *errors, int bytes, int sparse, int blocks) {
    __shared__ u32 lut[256];
    lut[threadIdx.x]=DEC[threadIdx.x];
    __syncthreads();
    int lane=threadIdx.x % 32;
    int g=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(g>=blocks) return;
    int first=offsets[g], end=offsets[g+1];
    if(sparse && (first==-1 || end==-1)) return;
    if(first<0 || first>end || end>bytes || (first&3) || (end&3) ||
       end-first<128 || end-first>BS) {
        if(!lane) atomicOr(errors,1);
        return;
    }
    u8 *dst=raw+g*BS;
    if(end-first==BS) {
        for(int i=lane; i<BS/4; i+=32) ((u32*)dst)[i]=((const u32*)(src+first))[i];
        return;
    }
    u32 state=((const u32*)(src+first))[lane];
    int pos=first+128;
    #pragma unroll 4
    for(int i=0;i<BS/32;++i) {
        u32 out=0;
        #pragma unroll
        for(int half=0;half<2;++half) {
            u32 code=lut[state & 255u];
            out |= (code&15u) << (4*half);
            state = (state>>8)*(code>>16) + ((code>>8)&255u);
            bool renorm = state < 65536u;
            u32 mask=__ballot_sync(FULL,renorm);
            int input=pos+rank_in(mask,lane);
            u32 extra=(renorm && input < end) ? src[input] : 0;
            if(renorm) state=(state<<8)|extra;
            pos += __popc(mask);
        }
        dst[i*32+lane]=out;
    }
    if (state!=65536u || pos>end || pos+3<end) atomicOr(errors,2);
}
"""


def source():
    assert len(FREQ) == 16 and sum(FREQ) == 256
    enc = [v * 256 + sum(FREQ[:i]) for i,v in enumerate(FREQ)]
    dec = [(v << 16) | (slot << 8) | i for i,v in enumerate(FREQ) for slot in range(v)]
    code = _CODE.replace("FREQ_TABLE", ",".join(map(str,enc))).replace("DECODE_TABLE", ",".join(map(str,dec)))
    return code.replace("RAW_BYTES",str(RAW)).replace("SCRATCH_BYTES",str(SCRATCH))


@lru_cache(maxsize=12)
def kernel(name, device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(source(), name)


def _launch(name, device, blocks, args):
    groups = blocks if name == "pack" else (blocks + 7)//8
    kernel(name, device)(grid=(groups,1,1),block=(THREADS,1,1),args=args+[blocks],
                         stream=torch.cuda.current_stream(device))


def encode(data):
    if (data.dtype not in (torch.uint8,torch.int8) or not data.is_cuda or not data.is_contiguous() or
            not data.nbytes or data.nbytes % RAW or data.nbytes > 256 * 1024**2 or data.data_ptr()%4):
        raise ValueError("Expected contiguous, word-aligned CUDA codec blocks")
    blocks = data.nbytes // RAW
    buf = torch.empty((blocks,SCRATCH), device=data.device, dtype=torch.uint8)
    sizes = torch.empty(blocks, device=data.device, dtype=torch.int32)
    tails = torch.empty_like(sizes)
    _launch("enc",data.device,blocks,[data,buf,sizes,tails])
    offsets = torch.empty(blocks+1,device=data.device,dtype=torch.int32)
    offsets[0] = 0
    torch.cumsum(sizes,dim=0,dtype=torch.int32,out=offsets[1:])
    packed = torch.empty(int(offsets[-1]),device=data.device,dtype=torch.uint8)
    _launch("pack",data.device,blocks,[data,buf,tails,offsets,packed])
    return packed,offsets


def decode_into(data,index,output,error,*,sparse=False):
    if (not (data.device == index.device == output.device == error.device) or not data.is_cuda
            or data.dtype != torch.uint8 or index.dtype != torch.int32 or error.dtype != torch.int32
            or error.numel() < 1 or index.numel() < 2 or data.nbytes >= 2**30 or data.data_ptr() % 4
            or output.nbytes != (index.numel()-1)*RAW or output.nbytes > 256*1024**2
            or output.dtype not in (torch.int8,torch.uint8) or output.data_ptr()%4
            or not all(x.is_contiguous() for x in (data,index,output,error))):
        raise ValueError("Invalid compressed buffer layout")
    _launch("dec",data.device,index.numel()-1,[data,index,output,error,data.nbytes,int(sparse)])
