"""Check byte order, separate scales and table ownership for SwiGLU-535."""
import os
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from safetensors import safe_open

from backend import t8_535 as fmt, stream, weights, unpack


def cases(device="cpu"):
    rnd=torch.Generator(device=device).manual_seed(9)
    q=torch.arange(256,device=device,dtype=torch.uint8).repeat(3*17,1).view(3,17,256)
    up=torch.tensor([4,-27,5,120,13,-45,-4,51],device=device,dtype=torch.int8)
    gate=(torch.randperm(32,device=device,generator=rnd)-16).to(torch.int8)
    s=torch.randn(3,34,generator=rnd,device=device)
    yield fmt.PAIR,[q,s,gate,up],torch.cat((gate[(q%32).long()],up[q.long()//32]),1).float().mul(s[:,:,None]).bfloat16()
    lng=torch.randint(0,32,(3,17,512),device=device,generator=rnd)
    q=((lng[:,:,::2]%16)+16*(lng[:,:,1::2]%16)).byte()
    high=sum((lng[:,:,i::8]//16)*(2**i) for i in range(8)).byte()
    s=s[:,:17].contiguous()
    yield fmt.DOWN,[q,high,s,gate],(gate[lng]*s[:,:,None]).bfloat16()


class MixedExpertTest(unittest.TestCase):
    def test_unpack_and_slice(self):
        for name,parts,ref in cases():
            self.assertTrue(torch.equal(weights.unpack(name,parts),ref))
            sub=stream._slice_bank(name,parts,1,3)
            self.assertTrue(torch.equal(weights.unpack(name,sub),ref[1:]))
            self.assertIs(sub[-1],parts[-1])
            if name==fmt.PAIR:
                self.assertIs(sub[-2],parts[-2])
            for z in range(4):
                bad=list(parts)
                bad[z]=bad[z][:-1]
                self.assertIsNone(unpack._arguments(name,bad))
                with self.assertRaises(ValueError):
                    weights.unpack(name,bad)
            self.assertIsNone(unpack.fast_unpack(name,[]))

    def test_bank_file_and_flat_projection_crossing(self):
        with TemporaryDirectory() as directory:
            for name,parts,ref in cases():
                cfg=dict(format=name,num_experts=len(ref),convrot_groupsize=256)
                for bank in (False,True):
                    key="block.layers.2.mlp." + ("moe_mlp.W_gate_up" if name==fmt.PAIR else "moe_mlp.W_down")
                    outs=ref if bank else ref[0]
                    tensors={key+"."+suffix: (v if bank or weights.is_shared_part(name,i,bank) else v[0]).contiguous()
                             for i,(suffix,v) in enumerate(zip(("weight",*fmt.PARTS[name]),parts))}
                    tensors[key+".comfy_quant"]=torch.tensor(list(json.dumps(cfg).encode()),dtype=torch.uint8)
                    p=Path(directory)/(name+str(bank)+".safetensors")
                    save_file(tensors,p)
                    with safe_open(p,framework="pt") as h:
                        matrix=weights.Matrix(h,key if bank else key+".weight",outs.shape,source=p)
                        self.assertTrue(matrix.rotated)
                        for a,b in ((0,len(outs)),(1,len(outs)-1)):
                            x=matrix.materialize(a,b,torch.device("cpu"))
                            self.assertTrue(torch.equal(x,outs[a:b]))
                        with self.assertRaises(ValueError):
                            weights.Matrix(h,key if bank else key+".weight",(*outs.shape[:-1],128),source=p)

    def test_tiled_banks_cuda(self):
        if os.getenv("T8_MAGI2_TEST_CUDA")!="1" or not torch.cuda.is_available() or unpack.triton is None:
            self.skipTest("opt-in CUDA")
        for name,parts,ref in cases("cuda"):
            parts=[x.repeat((4,)+(1,)*(x.ndim-1)) if x.ndim>1 else x for x in parts]
            result=unpack.fast_unpack(name,parts)
            self.assertIsNotNone(result)
            self.assertTrue(torch.equal(result,ref.repeat(4,1,1)))
