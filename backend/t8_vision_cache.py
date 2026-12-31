"""Optional graph-local, byte-bounded CPU cache shared by Qwen ViT and VAEs.

Session keys Qwen's standalone outputs by normalized visual inputs. ReferenceMemo
uses a disjoint namespace for Wan and EAR latents. Neither stores prompt
features, positions or causal LM states. The cache belongs to a ComfyUI node.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import os
from pathlib import Path
import threading

import torch

log=logging.getLogger(__name__)


def fingerprint(folder,weight_map,device):
    root=Path(folder).resolve()
    paths=set(weight_map.values())|{"config.json"}
    if (root/"model.safetensors.index.json").is_file():
        paths.add("model.safetensors.index.json")
    ids=[]
    for name in sorted(paths):
        if Path(name).name!=name or "\\" in name:
            raise ValueError("Invalid Qwen vision weight name")
        st=(root/name).stat()
        ids.append((name,st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    dev=torch.device(device)
    modes=(torch.are_deterministic_algorithms_enabled(),torch.get_float32_matmul_precision())
    if dev.type=="cuda":
        if dev.index is None:dev=torch.device("cuda",torch.cuda.current_device())
        modes+=tuple(getattr(torch.backends.cuda,n)() for n in (
            "flash_sdp_enabled","mem_efficient_sdp_enabled","math_sdp_enabled","cudnn_sdp_enabled")
            if hasattr(torch.backends.cuda,n))
    return (os.fspath(root),tuple(ids),str(dev),modes)


def stamp(kind,pixels,grid):
    # The same file can produce different pixels under another resize budget.
    # Key the processed tensors exactly, including temporal grid dimensions.
    h=hashlib.sha256()
    for x in (grid,pixels):
        raw=x.detach().contiguous().to(device="cpu")
        h.update(str((tuple(raw.shape),raw.dtype)).encode("ascii"))
        h.update(memoryview(raw.view(torch.uint8).reshape(-1).numpy()))
    return (kind,h.digest())


class VisualCache:
    def __init__(self,capacity_mib):
        if type(capacity_mib) is not int or not 0<=capacity_mib<=1024:
            raise ValueError("MAGI-2 vision feature budget must be 0 to 1024 MiB")
        self.capacity=capacity_mib*1024**2
        self.used=self.hits=self.misses=self.evictions=0
        self._entries=OrderedDict()
        self._lock=threading.Lock()

    def lookup(self,key):
        with self._lock:
            value=self._entries.get(key)
            if value is None:
                self.misses+=1
            else:
                self._entries.move_to_end(key)
                self.hits+=1
            return value

    def put(self,key,value):
        if not 0<value.nbytes<=self.capacity:
            return
        # Always own an independent CPU allocation, even for CPU inference.
        copy=value.detach().to("cpu",copy=True,memory_format=torch.contiguous_format)
        with self._lock:
            previous=self._entries.pop(key,None)
            if previous is not None:self.used-=previous.nbytes
            while self.used+copy.nbytes>self.capacity or len(self._entries)>=256:
                self.used-=self._entries.popitem(last=False)[1].nbytes
                self.evictions+=1
            self._entries[key]=copy
            self.used+=copy.nbytes


class Session:
    """One encoding call. Load the visual backbone only on a cache miss."""
    def __init__(self,folder,config,device,cache,loader,weight_map):
        self.device=torch.device(device)
        self.folder=folder
        self.config=config
        self.cache=cache
        self.loader=loader
        self.visual=None
        self.weight_map=weight_map
        self.version=fingerprint(self.folder,self.weight_map,self.device)
        config.vision_config._attn_implementation="sdpa"
        self.spatial_merge_size=config.vision_config.spatial_merge_size
        self.hits=self.misses=0

    def _check(self):
        if self.version!=fingerprint(self.folder,self.weight_map,self.device):
            raise RuntimeError("Qwen vision files or execution mode changed during encoding")

    def embed_media(self,kind,pixels,grid):
        key=(self.version,stamp(kind,pixels,grid))
        saved=self.cache.lookup(key)
        if saved is not None:
            self.hits+=1
            return saved.to(self.device)
        self.misses+=1
        if self.visual is None:
            self.visual=self.loader(self.folder,self.config,self.device)
            if self.visual.spatial_merge_size!=self.spatial_merge_size:
                raise ValueError("Unexpected Qwen vision merge size")
        pooled=self.visual(pixels.to(device=self.device,dtype=torch.bfloat16),
                           grid_thw=grid.to(self.device),return_dict=True).pooler_output
        self._check()
        self.cache.put(key,pooled)
        return pooled

    def finish(self):
        self._check()
        log.info("T8 MAGI-2 Qwen ViT cache: %d reused, %d encoded, %.2f / %.2f MiB CPU",
                 self.hits,self.misses,self.cache.used/2**20,self.cache.capacity/2**20)
