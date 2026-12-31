"""Graph-local cache of finished Qwen conditioning, with private CPU copies.

Keys include the actual inputs to the language model. Text-only inputs use
token IDs, not prompt normalization. For visual inputs also include the
realized embeddings, positions and mask. No raw prompt or output is saved
to disk. The visual backbone has its own independent cache.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import torch

from .t8_vision_cache import VisualCache

log=logging.getLogger(__name__)


def _stat(file):
    file=file.resolve(strict=True)
    st=file.stat()
    return (os.fspath(file),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def _files(path,assets):
    path=Path(path)
    assets=Path(assets)
    version=[_stat(assets/'config.json')]
    if path.is_file():
        version.append(_stat(path))
    else:
        version.append(_stat(path/'config.json'))
        index=path/'model.safetensors.index.json'
        if index.is_file():
            version.append(_stat(index))
            shards=set(json.loads(index.read_text(encoding='utf8'))['weight_map'].values())
            if not shards:raise ValueError('Empty Qwen shard index')
        else:shards={'model.safetensors'}
        for name in sorted(shards):
            if Path(name).name!=name or '\\' in name or not name.endswith('.safetensors'):
                raise ValueError('Invalid Qwen shard name')
            version.append(_stat(path/name))
    return tuple(version)


def _mode(device):
    dev=torch.device(device)
    mode=(torch.are_deterministic_algorithms_enabled(),torch.get_float32_matmul_precision(),
          str(torch.get_default_dtype()),os.getenv('MAGI2_T8_NATIVE'),os.getenv('MAGI2_T8_GGUF_FUSED'),
          os.getenv('TRITON_INTERPRET'))
    if dev.type=='cuda':
        if dev.index is None:dev=torch.device(dev.type,torch.cuda.current_device())
        mode+=tuple(getattr(torch.backends.cuda,n)() for n in (
            'flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled')
            if hasattr(torch.backends.cuda,n))
    try:mode+=(torch.is_autocast_enabled(dev.type),str(torch.get_autocast_dtype(dev.type)))
    except (TypeError,AttributeError):mode+=(torch.is_autocast_enabled(),)
    return str(dev),mode


def _signature(inputs):
    h=hashlib.sha256(str(int(inputs.start)).encode('ascii'))
    for value in (inputs.ids,inputs.embeds,inputs.positions,inputs.mask):
        if value is None:
            h.update(b'/none')
            continue
        cpu=value.detach().contiguous().to('cpu')
        h.update(str((tuple(cpu.shape),str(cpu.dtype))).encode('ascii'))
        h.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


class PromptCache:
    def __init__(self,capacity_mib):
        if type(capacity_mib)is not int or not 0<=capacity_mib<=1024:
            raise ValueError('MAGI-2 prompt cache must be 0 to 1024 MiB')
        self._store=VisualCache(capacity_mib)

    def counters(self):
        c=self._store
        return dict(hits=c.hits,misses=c.misses,evictions=c.evictions,used_bytes=c.used)

    def resolve(self,inputs,loader,*,path,assets,device,config,layer,interrupt,progress=None,method='single'):
        if not self._store.capacity:return loader(inputs)
        if not inputs:raise ValueError('No Qwen inputs')
        interrupt()
        description=json.dumps(config.to_dict(),sort_keys=True,default=str,ensure_ascii=False)
        desc=hashlib.sha256(description.encode('utf8')).digest()
        version=_files(path,assets),_mode(device)
        keys=[]
        found=[]
        missing=[]
        for i,item in enumerate(inputs):
            interrupt()
            key=(version,method,desc,layer,_signature(item))
            keys.append(key)
            hit=self._store.lookup(key)
            if hit is None:missing.append(i)
            found.append(hit)
        if missing:
            values=tuple(loader([inputs[i] for i in missing]))
            interrupt()
            if len(values)!=len(missing):raise ValueError('Incomplete Qwen encoding')
            for i,v in zip(missing,values,strict=True):
                if (v.dtype!=torch.bfloat16 or v.device.type!='cpu' or v.ndim!=2
                        or v.shape!=(inputs[i].ids.shape[-1]-inputs[i].start,config.hidden_size)
                        or not torch.isfinite(v).all()):
                    raise ValueError('Invalid Qwen conditioning')
                found[i]=v
        if version!=(_files(path,assets),_mode(device)):
            raise RuntimeError('Qwen weights or execution mode changed while encoding')
        interrupt()
        for i in missing:self._store.put(keys[i],found[i])
        if not missing and progress:progress(layer+1,layer+1)
        log.info('T8 MAGI-2 Qwen 提示词缓存命中 %d/%d，重新编码 %d 条。',len(inputs)-len(missing),
                 len(inputs),len(missing))
        # Never let a downstream node modify the hit stored for future jobs.
        return tuple(value if i in missing else value.clone() for i,value in enumerate(found))
