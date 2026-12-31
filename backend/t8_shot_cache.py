"""Bounded CPU copies of the most recent independent shot results.

Lifetime is one ComfyUI sampler instance. Nothing is written to disk. A
partial hit must go through a fresh StepPlan with the original seed offsets.
Neither the original graph tensors nor the cache entries are returned by
reference to a later graph.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import torch
from .t8_checkpoint import index_file, audio_stats
from .t8_lora import split_model

_MIB = 1024**2


def _identity(path):
    path = Path(path).resolve()
    try:
        st = path.stat()
    except FileNotFoundError:
        return str(path), None
    return str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _snapshot(root, files, banks):
    paths = (index_file(root), audio_stats(root), *(
        files or sorted(Path(root).glob("*.safetensors"))), *banks)
    return tuple(_identity(p) for p in dict.fromkeys(paths))


def _value(h, item):
    data = repr(item).encode("utf-8")
    h.update(len(data).to_bytes(8,"little"))
    h.update(data)


def _tensor(h, value):
    if value is None:
        _value(h,None)
        return
    _value(h,(tuple(value.shape),str(value.dtype)))
    # Avoid creating a second bytes object, including on BF16 inputs.
    raw = value.detach().contiguous().to(device="cpu").reshape(-1).view(torch.uint8)
    h.update(memoryview(raw.numpy()))


def _base(swap, files, patches, frame, seconds, fps):
    h = hashlib.sha256()
    sdp = tuple((name,getattr(torch.backends.cuda,name)()) for name in
                ("flash_sdp_enabled","mem_efficient_sdp_enabled","math_sdp_enabled","cudnn_sdp_enabled")
                if hasattr(torch.backends.cuda,name))
    _value(h,("shot-results-2",fields(swap),files,float(seconds),float(fps),
              torch.are_deterministic_algorithms_enabled(),torch.get_float32_matmul_precision(),
              torch.get_default_dtype(),torch.is_autocast_enabled(),sdp))
    _value(h,tuple(sorted((k,v) for k,v in os.environ.items() if k.startswith("MAGI2_T8_"))))
    _tensor(h,frame)
    for target, layers in sorted(patches.items()):
        _value(h,(target,len(layers)))
        for a,b,strength in layers:
            _value(h,float(strength))
            _tensor(h,a)
            _tensor(h,b)
    return h


def fields(swap):
    # Include also explicit memory/transfer choices. Conservatively re-run if
    # the user changes the execution policy for a benchmark.
    return tuple(sorted(vars(swap).items()))


def keys(plan,shots,width,height,seed,base):
    signatures = {}
    output = []
    for j,(source,n,(text,refs),s) in enumerate(zip(
            plan.sources,plan.steps,shots.items,plan.seeds(seed),strict=True)):
        if source not in signatures:
            h = base.copy()
            _tensor(h,text)
            if refs is None:
                _value(h,None)
            else:
                _value(h,(type(refs).__name__,getattr(refs,"audio_normalized",None),
                          tuple(refs.audio_parents)))
                for group in (refs.images,refs.videos,refs.audios):
                    _value(h,len(group))
                    for value in group:
                        _tensor(h,value)
            signatures[source] = h
        h = signatures[source].copy()
        _value(h,(s,n,plan.sizes[j] if plan.sizes else (width,height)))
        if plan.modes and plan.modes[j]!="full":
            _value(h,("shot_groups_v1",plan.modes[j]))
        output.append(h.digest())
    return tuple(output)


def _copy(item):
    v,a,*meta = item
    return v.detach().to("cpu",copy=True),a.detach().to("cpu",copy=True),*meta


def _size(item):
    return sum(t.numel()*t.element_size() for t in item[:2])


def _select(plan,shots,indices,width,height):
    if len(indices)==len(plan.steps):
        return plan,shots,width,height
    # plan.select expects 1-based indices in the unfiltered input. Compose
    # explicitly with the user's current selection, even if it was reordered.
    subset=replace(plan,selected=(),delays=())
    sub,items,width,height=subset.select(shots,",".join(str(i+1)for i in indices),width,height)
    if plan.selected:
        sub=replace(sub,selected=tuple(plan.selected[i] for i in indices))
    return sub,items,width,height


class ShotCache:
    def __init__(self):
        self._items = {}
        self._steps = {}
        self._lock = threading.Lock()

    def clear(self):
        with self._lock:
            self._items.clear()
            self._steps.clear()

    @torch.inference_mode()
    def sample(self,mib,loaded,plan,shots,width,height,seconds,fps,seed,frame,render,*,reuse_steps=False):
        if type(mib) is not int or not 1 <= mib <= 512:
            raise ValueError("分镜结果缓存范围是 1–512 MiB，填 0 关闭。")
        start = time.perf_counter()
        root,swap,files,_,patches = split_model(loaded)
        if (swap.projection_policy,swap.attention,swap.int4_kernel,swap.expert_policy)!=(
                "per_clip","dense","aligned","full"):
            raise ValueError("分镜结果复用请使用 per_clip、dense、aligned、full，或将 shot_cache_mib 设为 0。")
        plan.validate(shots,max(plan.steps),len(plan.steps))
        stamp = _snapshot(root,files,swap.expert_banks)
        base = _base(swap,stamp,patches,frame,seconds,fps)
        ids = keys(plan,shots,width,height,seed,base)
        limit = mib*_MIB
        slots = plan.selected or tuple(range(1,len(ids)+1))
        with self._lock:
            if sum(map(_size,self._items.values()))>limit:
                self._items.clear()
            if not reuse_steps or (sum(map(_size,self._items.values()))+
                                   sum(value.nbytes for value in self._steps.values())>limit):
                self._steps.clear()
            prior = dict(self._items)
            old_steps = dict(self._steps)
        predictions = None
        if reuse_steps:
            from .t8_step_cache import Predictions
            predictions = Predictions(base,old_steps,limit)
        missing = [i for i,key in enumerate(ids) if key not in prior]
        reused = [slots[i] for i,key in enumerate(ids) if key in prior]
        actual = [slots[i] for i in missing]
        if missing:
            sub,inputs,w,h = _select(plan,shots,missing,width,height)
            args = {"step_cache":predictions} if predictions is not None else {}
            rows,report = render(sub,inputs,w,h,**args)
            if len(rows)!=len(missing):
                raise ValueError("本次返回的分镜数与待采样分镜数不一致。")
            fresh = dict(zip(missing,rows,strict=True))
            info = json.loads(report)
        else:
            fresh = {}
            info = dict(mode="shot_cache",full_passes=0,seconds_sampling=0.,variants=0)
        if stamp != _snapshot(root,files,swap.expert_banks):
            self.clear()
            raise RuntimeError("采样期间模型文件发生变化，已清空分镜缓存，请重新加载模型。")
        results = [fresh[i] if i in fresh else _copy(prior[key]) for i,key in enumerate(ids)]
        # Do not publish partial results. Retain the most expensive shots
        # first. Unselected results can survive a small preview request.
        keep = {}
        used = 0
        for i in sorted(range(len(ids)),key=lambda i:-plan.steps[i]):
            key,item = ids[i],results[i]
            size = _size(item)
            if key in keep or used+size>limit:continue
            keep[key] = prior[key] if key in prior else _copy(item)
            used += size
        for key,item in prior.items():
            if key not in keep and used+_size(item)<=limit:
                keep[key] = item
                used += _size(item)
        steps,step_bytes = predictions.retain(limit-used) if predictions is not None else ({},0)
        with self._lock:
            self._items = keep
            self._steps = steps
        used+=step_bytes
        info["shot_cache"] = dict(budget_mib=mib,stored_bytes=used,entries=len(keep),
            requested=list(slots),steps=list(plan.steps),seeds=plan.seeds(seed),reused=reused,
            rendered=actual,elapsed_s=round(time.perf_counter()-start,6))
        if plan.modes:
            info["shot_cache"]["profiles"]=list(plan.modes)
        if predictions is not None:
            info["shot_cache"].update(step_bytes=step_bytes,step_entries=len(steps),
                                      reused_passes=predictions.hits,planned_passes=predictions.count)
        def listing(numbers):
            return "、".join(map(str,numbers)) or "无"
        message = f"成片编号按原顺序计。复用 {listing(reused)}，本次采样 {listing(actual)}。"
        if actual:
            message += "以下采样统计只计本次执行的分镜。" + info.get("summary_zh","")
        else:
            message += "本次没有运行扩散模型。"
        info["summary_zh"] = message
        return results,json.dumps(info,ensure_ascii=False,indent=2)
