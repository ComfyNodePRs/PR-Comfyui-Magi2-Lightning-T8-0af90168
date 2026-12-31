"""Pass a streaming MAGI-2 handle through ComfyUI's model-only LoRA loader."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .t8_lora import shapes, validate


_PREFIX = "diffusion_model."


class _Targets(torch.nn.Module):
    """Expose only the logical keys the T8 sampler can actually patch.

    ModelPatcher.clone shares the model object but copies the patch lists. Keep
    only the original T8 handle here, never a clone's active LoRA stack.
    """

    def __init__(self, loaded):
        super().__init__()
        from .t8_advanced import JointClock
        self.loaded = loaded
        self.model_config = SimpleNamespace(unet_config={})
        self.model_sampling = JointClock()
        # No generic RGB or tiny-VAE decoder for the joint video/audio state.
        self.latent_format = SimpleNamespace(latent_channels=48,taesd_decoder_name=None,
                                             latent_rgb_factors=None)
        self.targets = dict.fromkeys(_PREFIX + name for name in shapes())

    def process_latent_out(self, samples):
        if not getattr(samples,"is_nested",False):
            raise TypeError("请使用 T8 联合音视频采样准备与 SamplerCustomAdvanced。")
        return samples

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        # ComfyUI's generic LoRA key mapping needs names only. Its size estimator
        # sums tensor.nbytes, so avoid even meta tensors of the full model size.
        if destination is None:
            destination = {}
        empty = torch.empty(0, device="cpu")
        destination.update((prefix + key, empty) for key in self.targets)
        return destination


def _factors(adapter, key):
    # Current LoRAAdapter and the older ("lora", weights) representation
    # both store the up projection first. T8 expects (down, up, scale).
    if getattr(adapter, "name", None) == "lora" or type(adapter).__name__ == "LoRAAdapter":
        weights = getattr(adapter, "weights", None)
    elif isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "lora":
        weights = adapter[1]
    else:
        raise ValueError(f"{key} 仅支持普通 LoRA，不支持其他补丁类型。")
    if (not isinstance(weights, (tuple, list)) or not 2 <= len(weights) <= 6
            or any(item is not None for item in weights[3:])):
        raise ValueError(f"{key} 不支持 LoCon、DoRA 或改变权重形状的 LoRA。")
    return weights[1], weights[0], weights[2] if len(weights) >= 3 else None


def to_comfy(loaded):
    """Wrap a T8 loader tuple without opening any checkpoint or CUDA device."""
    from comfy.model_patcher import ModelPatcher

    class MAGI2Patcher(ModelPatcher):
        def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
            if strength_patch == 0:
                return []
            if not patches:
                raise ValueError(
                    "LoRA 未匹配任何 MAGI-2 投影。官方加载器需要 diffusion_model. "
                    "或 lora_unet_ 前缀，裸键请使用 T8 LoRA 加载器。"
                )
            if strength_model != 1.0:
                raise ValueError("MAGI-2 不支持缩放基础权重。")
            for key, adapter in patches.items():
                if not isinstance(key, str) or key not in self.model.targets:
                    raise ValueError(f"不支持的 MAGI-2 LoRA 目标或切片 {key!r}")
                _factors(adapter, key)
            return super().add_patches(patches, strength_patch, strength_model)

    cpu = torch.device("cpu")
    return MAGI2Patcher(_Targets(loaded), cpu, cpu)


def append_to_comfy(patcher, layer):
    """Clone a T8 MODEL and append one already validated raw adapter.

    The raw reader has already folded alpha/rank into scale, including
    three-way modality projections. Keep that exact strength per key.
    """
    if not isinstance(getattr(patcher, "model", None), _Targets):
        raise TypeError("需要由 T8 MAGI-2 加载器生成的 MODEL。")
    if not layer:
        raise ValueError("LoRA 未匹配任何 MAGI-2 投影。")
    try:
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        LoRAAdapter = None
    by_scale = {}
    for key, entries in layer.items():
        ((down, up, scale),) = entries
        weights = (up, down, None, None, None, None)
        full = _PREFIX + key
        if full not in patcher.model.targets:
            raise ValueError(f"不支持的 MAGI-2 LoRA 目标 {key!r}")
        if scale:
            adapter = LoRAAdapter(set(), weights) if LoRAAdapter is not None else ("lora", weights)
            by_scale.setdefault(scale, {})[full] = adapter
    result = patcher.clone()
    for scale, entries in by_scale.items():
        applied = result.add_patches(entries, strength_patch=scale)
        if set(applied) != set(entries):
            raise RuntimeError("ComfyUI 未能完整加载 MAGI-2 LoRA。")
    return result


def from_comfy(patcher):
    """Return (T8 handle, per-weight ordered tuples of validated A, B, scale)."""
    model = getattr(patcher, "model", None)
    if not isinstance(model, _Targets):
        raise TypeError("需要由 T8 MAGI-2 加载器生成的 MODEL。")
    if any(getattr(patcher, name, None) for name in
           ("object_patches", "weight_wrapper_patches", "hook_patches", "injections")):
        raise ValueError("MAGI-2 仅支持普通 LoRA 权重补丁。")
    result = {}
    for full_key, entries in patcher.patches.items():
        if full_key not in model.targets:
            raise ValueError(f"不支持的 MAGI-2 LoRA 目标 {full_key!r}")
        key = full_key.removeprefix(_PREFIX)
        layers = []
        for entry in entries:
            # Some older hosts omit the optional offset and transform fields.
            if (not 3 <= len(entry) <= 5 or entry[2] != 1.0
                    or any(field is not None for field in entry[3:])):
                raise ValueError(f"{key} 不支持基础权重缩放、切片或自定义补丁函数。")
            strength, adapter = entry[:2]
            if strength == 0:
                continue
            down, up, alpha = _factors(adapter, key)
            layers.append(validate(key, down, up, strength, alpha=alpha))
        if layers:
            result[key] = tuple(layers)
    return model.loaded, result
