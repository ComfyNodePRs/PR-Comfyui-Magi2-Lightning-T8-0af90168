# SPDX-License-Identifier: Apache-2.0
"""Opt-in ComfyUI KSampler integration scoped to one cloned ModelPatcher.

ComfyUI chooses the clock, sampler, seed and optional native noise, and owns
the UI callback. MAGI-2 still needs one joint forward at its two shifted times.
No module-level patch or persistent sampling state is installed.
"""
from __future__ import annotations

import json
import torch

from .t8_advanced import Layout,JointGuider,SeparateNoise
from .t8_comfy_io import extract

NAME="t8_magi2_joint_euler"
NOISE=("magi2","comfy")


def positive_only(guider):
    if guider.cfg!=1.:
        raise ValueError("MAGI-2 使用单次正面条件推理。请将 KSampler 的 CFG 设置为 1。")
    conds=guider.original_conds
    if set(conds)!={"positive","negative"} or conds["negative"]:
        raise ValueError("请将 T8 的空负面条件接到 KSampler，不支持负面提示词。")
    entries=[]
    for entry in conds["positive"]:
        meta=dict(entry)
        if meta.pop("model_conds",None):
            raise ValueError("KSampler 的 MAGI-2 分支只支持 T8 原始文本条件。")
        meta.pop("uuid",None)
        entries.append([meta.pop("cross_attn",None),meta])
    return extract(entries)


class JointOuter:
    def __init__(self,layout,first_frame,ref_latents,noise_mode,unwrap,runner):
        self.layout=layout
        self.first_frame,self.ref_latents=first_frame,ref_latents
        self.mode=noise_mode
        self.unwrap,self.runner=unwrap,runner

    @torch.inference_mode()
    def __call__(self,executor,noise,latent_image,sampler,sigmas,denoise_mask=None,callback=None,
                 disable_pbar=False,seed=None,latent_shapes=None):
        from comfy import utils,model_management
        from comfy.nested_tensor import NestedTensor
        if len(executor.wrappers)!=1:
            raise ValueError("请移除额外的外层采样补丁，再使用 MAGI-2 联合音视频 KSampler。")
        current=executor.class_obj
        features=positive_only(current)
        shapes=self.layout.shapes()
        if not latent_shapes or tuple(map(tuple,latent_shapes))!=shapes:
            raise ValueError("请把当前 T8 KSampler 准备节点的联合音视频 LATENT 接到 latent_image。")
        if denoise_mask is not None:
            raise ValueError("MAGI-2 不支持 KSampler 的局部噪声遮罩。")
        def separate(x):
            return NestedTensor(utils.unpack_latents(x,latent_shapes))
        state=separate(latent_image)
        if self.mode=="magi2":
            if not bool(torch.count_nonzero(noise)):
                raise ValueError("如需禁用原生噪声，请改用 comfy 噪声模式。")
            z=SeparateNoise(seed).generate_noise({"samples":state,"t8_magi2_layout":self.layout})
        else:
            z=separate(noise)
        def update(i,denoised,xt,total):
            callback(i,utils.pack_latents(denoised.unbind())[0],utils.pack_latents(xt.unbind())[0],total)
        # Take the actual patcher at execution time. LoRA nodes may be
        # connected on either side of the T8 preparation node.
        patcher=current.model_patcher
        loaded,_=self.unwrap(patcher)
        guide=JointGuider(patcher,loaded,features,self.layout,self.first_frame,self.ref_latents,self.runner)
        result=guide.sample(z,state,sampler,sigmas,callback=update if callback else None,
                            disable_pbar=disable_pbar,seed=seed)
        packed=utils.pack_latents(result.unbind())[0].to(device=model_management.intermediate_device(),
                                                        dtype=model_management.intermediate_dtype())
        report=json.loads(result.t8_report)
        report.update(host_sampler="KSampler",host_noise=self.mode)
        # The host unpacks views of one contiguous tensor, stripping custom
        # NestedTensor attributes. Attach only immutable metadata to that
        # result storage. A copied latent gets no report instead of a stale one.
        try:
            packed.untyped_storage()._t8_magi2_report=(self.layout,json.dumps(report,ensure_ascii=False,indent=2))
        except (RuntimeError,AttributeError,TypeError):
            pass
        return packed


def prepare(model,width,height,seconds,fps,noise_mode,first_frame,ref_latents,unwrap,runner):
    from comfy.patcher_extension import WrappersMP
    if noise_mode not in NOISE:
        raise ValueError("请选择 magi2 或 comfy 噪声模式。")
    unwrap(model)
    layout=Layout(width,height,seconds,fps)
    empty=layout.empty()
    outer=WrappersMP.OUTER_SAMPLE
    if any(getattr(model,"wrappers",{}).get(outer,{}).values()):
        raise ValueError("请直接接入 MAGI-2 的 MODEL，每条 KSampler 链只需一个采样准备节点。")
    clone=model.clone()
    clone.add_wrapper_with_key(outer,NAME,JointOuter(layout,first_frame,ref_latents,noise_mode,unwrap,runner))
    return clone,[],empty


def result_report(video,audio,layout):
    try:
        shared=video.untyped_storage()
        if shared is not audio.untyped_storage():
            return
        if (video.storage_offset()!=0 or audio.storage_offset()!=video.numel()
                or shared.nbytes()!=video.nbytes+audio.nbytes):
            return
        spec,message=shared._t8_magi2_report
        if spec==layout and type(message) is str:
            return message
    except (RuntimeError,AttributeError,TypeError,ValueError):
        pass
