"""Load each Qwen decoder block once for several independent prompt encodings."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from . import text


@dataclass
class Inputs:
    ids: object
    start: int
    embeds: object = None
    positions: object = None
    mask: object = None


def split_prompts(source):
    """A nonempty line is one shot. Leave spaces untouched for Qwen tokenization."""
    if not isinstance(source, str):
        raise TypeError("请每行输入一个分镜提示词。")
    result = tuple(s for s in source.splitlines() if s.strip())
    if not 2 <= len(result) <= 12:
        raise ValueError("请每行输入一个提示词，合计 2–12 个非空分镜。")
    return result


def _stream_many(config, weights, prompts, device, interrupt, *, progress=None,
                 feature_layer=text.FEATURE_LAYER):
    """Resolve mask and RoPE through the installed Qwen, then iterate layer first.

    Each input receives its own original length, masks and positions without
    padding. No recurrent states or attention keys pass between prompts.
    """
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    class Layout(torch.nn.Module):
        def forward(self, hidden_states, *args, **kwargs):
            if kwargs.get("past_key_values") is not None:
                raise RuntimeError("MAGI-2 shot encoding expects a stateless Qwen decoder")
            calls.append((args, kwargs))
            return hidden_states

    if not prompts or not 0 <= feature_layer < config.num_hidden_layers:
        raise ValueError("Invalid Qwen encoding plan")
    with torch.inference_mode():
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Qwen3_5TextModel(config)
        layers = model.layers[:feature_layer + 1]
        model.norm = torch.nn.Identity()
        model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to(device=device)
        model.eval().requires_grad_(False)
        model.layers = torch.nn.ModuleList(Layout() for _ in layers)
        hidden, layouts = [], []
        for p in prompts:
            interrupt()
            if p.ids.ndim != 2 or p.ids.shape[0] != 1 or not 0 <= p.start < p.ids.shape[1]:
                raise ValueError("Invalid MAGI-2 prompt token range")
            vector = weights.embeddings(p.ids, device) if p.embeds is None else p.embeds
            mask = torch.ones_like(p.ids, device=device) if p.mask is None else p.mask
            calls = []
            args = {} if p.positions is None else {"position_ids": p.positions}
            model(inputs_embeds=vector, attention_mask=mask, use_cache=False, return_dict=True, **args)
            if len(calls) != len(layers):
                raise RuntimeError("The installed Qwen decoder skipped a required layer")
            hidden.append(vector)
            layouts.append(calls)
        del model, vector, mask
        prefetch = getattr(weights, "prefetch_layers", None)
        with prefetch(device, len(layers)) if prefetch is not None else nullcontext():
            for i, layer in enumerate(layers):
                interrupt()
                try:
                    weights.layer(i, layer, device)
                    for j, layout in enumerate(layouts):
                        interrupt()
                        positional, named = layout[i]
                        hidden[j] = layer(hidden[j], *positional, **named)
                finally:
                    layer.to_empty(device="meta")
                if progress:
                    progress(i + 1, len(layers))
        features = tuple(h[0, p.start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
                         for h, p in zip(hidden, prompts, strict=True))
        if any(not torch.isfinite(f).all() for f in features):
            raise ValueError("Qwen3.5-27B returned nonfinite MAGI-2 shot features")
        return features


def _visual_suffix(raw, original, prompt, full, tokenizer, weights, device):
    """Reuse only visual embeddings and static placeholder IDs for this shot list."""
    import torch
    data, start = text._rebuild_prompt_suffix(dict(raw), tokenizer, prompt)
    ids = data["input_ids"]
    if start != original.start or not torch.equal(ids[:, :start], original.ids[:, :start]):
        raise ValueError("Shared MAGI-2 reference prefix mismatch")
    suffix = ids[:, start:]
    reserved = (full.image_token_id, full.video_token_id)
    if any(torch.any(suffix == v) for v in reserved if v is not None):
        raise ValueError("Do not insert reserved Qwen visual tokens in the prompt")
    vector = torch.cat((original.embeds[:, :start], weights.embeddings(suffix, device)), dim=1)
    positions = text._multimodal_positions(full, data, vector, device)
    return Inputs(ids, start, vector, positions, data["attention_mask"].to(device))


def encode(path, prompts, device, interrupt=lambda: None, *, roots=(), progress=None, references=None,
           vision_cache=None, prompt_cache=None):
    """Encode 2–12 prompts with optional shared image, video and audio conditions."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5TextConfig
    from .encoders import check_files, tokenizer_directory
    from .references import ReferenceBundle, check_limits, normalize_prompt_aliases

    if isinstance(prompts, str) or not 2 <= len(prompts) <= 12:
        raise ValueError("Expected 2–12 independent MAGI-2 prompts")
    interrupt()
    path = Path(path)
    check_files(path)
    groups = ()
    if references is not None:
        if not isinstance(references, ReferenceBundle):
            raise TypeError("Expected MAGI2_REFERENCES bundle")
        groups = references.groups
        check_limits(groups)
        if groups:
            prompts = [normalize_prompt_aliases(p) for p in prompts]

    # Duplicate prompts with identical references can share a single prefill.
    unique = dict.fromkeys(prompts)
    inputs = []
    if not (references and references.has_visual):
        assets = tokenizer_directory(path, roots)
        config = Qwen3_5TextConfig.from_pretrained(assets, local_files_only=True)
        weights = None
        tok = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
        inputs = [Inputs(*text._tokens(tok, p, groups)) for p in unique]
        del tok
    else:
        folder = text.vision_directory(path, roots, need_video=references.has_video)
        full = Qwen3_5Config.from_pretrained(folder, local_files_only=True)
        config = full.text_config
        if config.num_hidden_layers != 64 or config.hidden_size != text.FEATURE_WIDTH:
            raise ValueError("MAGI-2 requires Qwen3.5-27B for shot encoding")
        weights = text._reader(path, config)
        assets = folder if (folder / "tokenizer.json").is_file() else tokenizer_directory(path, roots)
        processor = text._load_processor(folder, assets)
        with torch.inference_mode():
            interrupt()
            order = iter(unique)
            raw, start = text._multimodal_inputs(processor, next(order), groups)
            embeds, pos = text._encode_visual(folder,full,weights,raw,device,interrupt,vision_cache)
            inputs.append(Inputs(raw["input_ids"], start, embeds, pos, raw["attention_mask"].to(device)))
            for name in ("pixel_values", "pixel_values_videos"):
                raw.pop(name, None)
            for prompt in order:
                interrupt()
                inputs.append(_visual_suffix(raw, inputs[0], prompt, full,
                                             processor.tokenizer, weights, device))
            del raw, processor
    def compute(missing):
        reader = text._reader(path, config) if weights is None else weights
        return _stream_many(config, reader, missing, device, interrupt, progress=progress)
    if prompt_cache is None:
        features = compute(inputs)
    else:
        source = folder if references and references.has_visual else assets
        features = prompt_cache.resolve(inputs,compute,path=path,assets=source,device=device,config=config,
                                        layer=text.FEATURE_LAYER,interrupt=interrupt,
                                        progress=progress,method="list")
    lookup = dict(zip(unique, features, strict=True))
    return tuple(lookup[p] for p in prompts)
