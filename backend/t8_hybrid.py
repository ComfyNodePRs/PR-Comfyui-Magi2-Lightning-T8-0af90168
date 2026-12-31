"""Use a ConvRot transformer with a separate FITQ MoE bank.

Only W_gate_up/W_down are replaced. Adapters, QKV, time, shared experts,
split/merge projections and routing all come from the original transformer.
No on-disk conversion or tensor renaming is required.
"""
from __future__ import annotations
import os
import re
from pathlib import Path

from . import t8_fitq
from .weights import Matrix, _tensor_offsets, _MIN_CACHE_BYTES

PRIMARY = "MAGI-2-INT4-ConvRot"
INDICES = range(2,38)
PRIORITIES = {"off":None,"energy_320":(False,320),"energy_640":(False,640),
              "energy_1024":(False,1024),"av_320":(True,320),"av_640":(True,640)}


def priority(value):
    if not isinstance(value,str) or value not in PRIORITIES:
        raise ValueError("不支持的 MAGI-2 专家精度选项。")
    return value!="off"


def selected_options(swap,device):
    """The selector needs separate clip boundaries and ordered accumulation."""
    if not priority(getattr(swap,"int4_priority","off")):
        return swap
    import torch
    from dataclasses import replace
    if not swap.prefetch or torch.device(device).type!="cuda":
        raise ValueError("逐专家选精度需要启用预取和 CUDA。")
    return replace(swap,projection_policy="per_clip",int4_kernel="aligned")


def parse_layers(text):
    """Parse the transformer index printed on each MoE shard, inclusive."""
    if not isinstance(text,str) or len(text)>512:
        raise ValueError("请按 2-7, 14, 26-31 的格式填写保留 INT4 的路由层。")
    if not text.strip():
        return ()
    result=set()
    for term in re.split(r"[,，]",text):
        m=re.fullmatch(r"\s*([0-9]{1,2})(?:\s*-\s*([0-9]{1,2}))?\s*",term)
        if not m:
            raise ValueError("保留层请填写 2 到 37 的层号或闭区间，用逗号分隔。")
        a,b=int(m[1]),int(m[2] or m[1])
        if not 2<=a<=b<=37:
            raise ValueError("路由层范围为 2 到 37，请按从小到大填写区间。")
        result.update(range(a,b+1))
    return tuple(sorted(result))


def check_precision(layers,opening):
    if (type(layers) is not tuple or any(type(i) is not int or i not in INDICES for i in layers)
            or tuple(sorted(set(layers)))!=layers):
        raise ValueError("保留的 INT4 路由层必须是 2 到 37 之间的升序列表。")
    if type(opening) is not int or not 0<=opening<=25:
        raise ValueError("开头使用 INT4 的轮数必须是 0 到 25 的整数。")


def check_prefix(plan,opening):
    """Check that switching the bank is per shot, even when batching shots."""
    if not opening or plan is None:
        return
    if plan.grouped:
        for j in range(len(plan.steps)):
            local=[i for i,row in enumerate(plan.grouped)if row[j] is not None]
            n=min(len(local),opening)
            if local[:n]!=list(range(n)):
                raise ValueError("开头使用 INT4 时必须先同步各镜头的起始轮。")
    elif any(plan.delays):
        raise ValueError("开头使用 INT4 时不允许分镜延迟起步。")

def check_files(paths):
    if not isinstance(paths,tuple) or len(paths)!=len(INDICES):
        raise ValueError("混合加载需要 36 个 FITQ 专家分片。")
    parent=Path(paths[0]).parent
    for i,path in zip(INDICES,paths,strict=True):
        if Path(path)!=parent/f"moe_layer_{i:02d}.safetensors":
            raise ValueError("FITQ 专家分片必须来自同一个模型，按 02–37 层依次加载。")

def source(root,files):
    check_files(files)
    if Path(root).name.casefold()!=PRIMARY.casefold():
        raise ValueError(f"混合专家只可接入 {PRIMARY} 主模型。")
    return tuple(map(Path,files))

def pair(index,base,files,native=()):
    if index in INDICES and index not in native:
        return base,files[index-2]
    return base,None

class Layer(t8_fitq.Layer):
    """All ordinary projections keep their ConvRot encoding and LoRA basis."""
    def matrix(self,handle,key,shape,cache):
        value=Matrix(handle,key,shape,cache,source=self.path)
        if self.release_map:
            value.release_map(cache)
        return value


class NativeLayer(Layer):
    """Use the native expert and its own scales and rotation together.

    A temporary opening layer must not consume the RAM reserved for the
    FITQ bank. The common dense projections can still be retained.
    """
    def __init__(self,core,path,device,release_map,*,temporary):
        super().__init__(core,path,device,release_map=release_map)
        self.primary=core
        self.temporary=temporary

    def experts(self,key,shape,cache):
        owner=None if self.temporary else cache
        value=Matrix(self.primary,key,shape,owner,source=self.path)
        if self.release_map:
            value.release_map(owner)
        return value

def attach_alternative(moe,handle,path,device,i):
    """Small row descriptors only, with the correct INT4 rotation and scales."""
    source=NativeLayer(handle,path,device,True,temporary=True)
    pair=[]
    for suffix in ("W_gate_up","W_down"):
        base=getattr(moe,"source_"+suffix)
        if base.fmt!="fitq2":
            raise ValueError("Expected a FITQ pair for mixed expert execution")
        key=f"block.layers.{i}.mlp.moe_mlp.{suffix}"
        m=source.experts(key,base.shape,None)
        if m.fmt!="convrot_w4a4":
            raise ValueError("Expected MAGI-2 INT4 ConvRot experts")
        pair.append(m)
    moe._t8_native_experts=tuple(pair)


def tensor_inventory(offsets, *, native=False):
    """Enumerate only data that is actually consumed from a primary shard."""
    always=(".linear_g.weight",".router.weight",".mhc_attn.proj.weight",".mhc_mlp.proj.weight")
    for key,(a,b) in offsets.items():
        if not key.startswith("block.layers."):
            continue
        if ".moe_mlp.W_" in key:
            # Only permanent native layers request their own expert scales.
            # Their large weights are streamed by row and never reserved here.
            if native and key.endswith(".weight_scale") and key.removesuffix(".weight_scale")+".comfy_quant" in offsets:
                yield 1,key,b-a
            continue
        if key.endswith(always):
            yield 0,key,b-a
        elif key.endswith(".weight") and key.removesuffix(".weight")+".comfy_quant" in offsets:
            yield 2,key,b-a
        elif key.endswith(".weight_scale") and key.removesuffix(".weight_scale")+".comfy_quant" in offsets:
            yield 0,key,b-a

def scale_inventory(indices):
    for i in indices:
        for h in range(16):
            for name,n in (("w13",4096),("w2",512)):
                yield 1,f"block.layers.{i}.mlp.heads.{h}.{name}.s_row",256*n*4

def allocate(entries,available):
    """Device keys and a conservative allowance for the remaining RAM tensors."""
    chosen=set()
    reserve=0
    for rank,key,size in sorted(entries,key=lambda x:x[0]):
        if size<=available:
            chosen.add(key)
            available-=size
        elif size>=_MIN_CACHE_BYTES or key.endswith(".s_row"):
            reserve+=size
    return chosen,reserve

def plan(files,cache,interrupt,options):
    if (cache is None or cache.frozen or getattr(cache,'hybrid_ready',False) or not cache.direct_cache
            or not options.prefetch or cache.device.type!="cuda"):
        return
    entries=[]
    retained=getattr(options,"int4_layers",())
    for i,file in enumerate(files):
        interrupt()
        file=Path(file)
        stat=file.stat()
        layout=_tensor_offsets(str(file),stat.st_size,stat.st_mtime_ns)
        if not layout:
            return
        entries.extend(tensor_inventory(layout,native=i in retained))
    entries.extend(scale_inventory(i for i in INDICES if i<len(files) and i not in retained))
    cache._gpu_keys,reserve=allocate(entries,cache.vram_remaining)
    if cache._gpu_keys and os.getenv("MAGI2_T8_BULK_CACHE","1")!="0":
        from .t8_bulk import BulkCache
        cache.bulk=BulkCache()
    t8_fitq.plan_rows(cache,reserve,options)
    if retained and getattr(cache,"fitq_row_bytes",0):
        from .t8_hot_rows import STRIDE
        cache.row_limit=max(1,min(4096,cache.fitq_row_bytes//STRIDE))
    cache.hybrid_ready=True
