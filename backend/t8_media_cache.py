"""Invocation-local staging for reference VAE latents in a bounded CPU LRU."""
from __future__ import annotations
import hashlib
import logging
from pathlib import Path
import torch
from .t8_vision_cache import VisualCache


def _file(path):
    path=Path(path).resolve(strict=True)
    st=path.stat()
    return str(path),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def _runtime(device):
    dev=torch.device(device)
    if dev.type=="cuda" and dev.index is None:
        dev=torch.device("cuda",torch.cuda.current_device())
    cudnn=torch.backends.cudnn
    state=(str(dev),torch.get_float32_matmul_precision(),torch.are_deterministic_algorithms_enabled(),
           cudnn.deterministic,cudnn.benchmark,cudnn.allow_tf32,torch.get_default_dtype())
    if dev.type in ("cpu","cuda"):
        try:
            active=torch.is_autocast_enabled(dev.type)
            dtype=torch.get_autocast_dtype(dev.type) if active else None
        except TypeError:  # Older versions expose separate CPU/GPU accessors.
            active=torch.is_autocast_enabled() if dev.type=="cuda" else torch.is_autocast_cpu_enabled()
            dtype=(torch.get_autocast_gpu_dtype() if dev.type=="cuda" else torch.get_autocast_cpu_dtype()) if active else None
        state+=(active,dtype)
    if dev.type=="cpu":
        state+=(torch.get_num_threads(),)
    return state


def _content(x):
    # Hash the actual source, including layout dimensions. Never copy a
    # full movie just to make a non-contiguous slice hashable.
    import numpy as np
    if isinstance(x,torch.Tensor):
        x=x.detach().to("cpu").contiguous().numpy()
    elif not isinstance(x,np.ndarray):
        return None
    if x.dtype.hasobject or x.ndim<1:
        return None
    h=hashlib.sha256()
    if x.flags.c_contiguous:
        h.update(memoryview(x).cast("B"))
    else:
        for row in x:
            h.update(memoryview(np.ascontiguousarray(row)).cast("B"))
    return tuple(x.shape),x.dtype.str,h.digest()


class ReferenceMemo:
    def __init__(self,cache,device):
        if cache is not None and not isinstance(cache,VisualCache):
            raise TypeError("Expected T8 MAGI-2 visual cache")
        self.cache=cache if cache is not None and cache.capacity else None
        self.runtime=_runtime(device) if self.cache is not None else None
        self.sources={}
        self.pending={}
        self.reused=self.encoded=0

    def key(self,kind,x,setting,*weights):
        if self.cache is None:
            return None
        files=[]
        for file in weights:
            if file is not None and file not in self.sources:
                self.sources[file]=_file(file)
            files.append(self.sources.get(file))
        content=_content(x)
        if content is not None:
            return "reference-vae",self.runtime,kind,tuple(files),setting,content

    def get(self,key):
        if key is None:
            return None
        value=self.pending.get(key)
        if value is None:
            value=self.cache.lookup(key)
        if value is not None:
            self.reused+=1
        # Return no views into a reusable entry, including repeated references
        # within one bundle. Audio parent IDs are never part of a latent.
        return value.clone() if value is not None else None

    def remember(self,key,value):
        self.encoded+=1
        if key is not None and value.nbytes<=self.cache.capacity:
            self.pending[key]=value

    def publish(self):
        if self.cache is None:
            return
        if any(_file(file)!=stamp for file,stamp in self.sources.items()):
            raise RuntimeError("参考编码期间权重或音频统计文件发生改变，请重新执行。")
        for key,value in self.pending.items():
            self.cache.put(key,value)
        self.pending.clear()
        logging.getLogger(__name__).info(
            "T8 MAGI-2 reference VAE cache: %d reused, %d encoded, %.2f / %.2f MiB CPU",
            self.reused,self.encoded,self.cache.used/1024**2,self.cache.capacity/1024**2)
