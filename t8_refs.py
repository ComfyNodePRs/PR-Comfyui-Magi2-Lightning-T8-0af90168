"""ComfyUI multi-reference routing, prompt validation and CPU previews for MAGI-2."""
from __future__ import annotations

import re
from collections import Counter


_CATEGORY = "T8/MAGI-2/多参"
_SOCKET = "MAGI2_REFERENCES"
_KINDS = {"image": "figure", "video": "video", "audio": "audio"}


def _validate(bundle):
    from .backend.references import ReferenceBundle, check_limits

    if not isinstance(bundle, ReferenceBundle):
        raise TypeError("请连接本插件的 MAGI-2 参考素材输出。")
    if not bundle.groups:
        raise ValueError("至少需要一组参考素材。")
    check_limits(bundle.groups)


def _slots(bundle):
    """Count standalone audio only, exactly as backend.text labels Qwen inputs."""
    counts = Counter()
    for index, group in enumerate(bundle.groups, 1):
        kind = _KINDS[group.kind]
        counts[kind] += 1
        yield f"ref_{index}", f"{kind}_{counts[kind]}", group


def _report(bundle, sources=None):
    lines = []
    for index, (ref, label, group) in enumerate(_slots(bundle)):
        if group.kind == "image":
            h, w = group.image.shape[:2]
            info = f"图片 {w}×{h}"
        elif group.kind == "video":
            n, h, w = group.video_frames.shape[:3]
            info = f"视频 {w}×{h} · {n} 帧 · {group.video_seconds:.2f} 秒"
            if group.audio is not None:
                track = "原声" if group.audio.own_track else "外接音轨"
                info += f" · {track} {group.audio_seconds:.2f} 秒"
        else:
            info = f"独立音频 {group.audio_seconds:.2f} 秒 · {group.audio.sample_rate} Hz"
        source = f" · {sources[index]}" if sources is not None else ""
        lines.append(f"{ref} / {label}　{info}{source}")
    return "\n".join(lines)


def _ordered_keys(order, connected):
    if not order.strip():
        return list(connected)
    keys = [k for k in re.split(r"[\s,，、]+", order.casefold()) if k]
    if len(keys) != len(set(keys)) or set(keys) != set(connected):
        names = ", ".join(connected) or "无"
        raise ValueError(f"order 应把本节点已连接的素材各列一次。当前连接为 {names}。"
                         "可留空自动排序，配音轨跟随对应视频。")
    return keys


class T8MAGI2MultiReference:
    _limits = {"image":6,"video":2,"audio":2}
    CATEGORY = _CATEGORY
    FUNCTION = "assemble"
    RETURN_TYPES = (_SOCKET, "STRING")
    RETURN_NAMES = ("references", "report")
    DESCRIPTION = (
        "按顺序合并图、视频和音频。上游参考始终在前，图片批次逐张编号。"
        "输出同时接文本编码和参考编码。单个视频或独立音频应为 2–30 秒。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        optional = {"references": (_SOCKET, {"tooltip": "追加到已有参考组之后，保留此前所有编号。"})}
        for i in range(1, 7):
            optional[f"image_{i}"] = ("IMAGE", {"tooltip": f"i{i} · 单图或图片批次，批次内逐张编号。"})
        for i in (1, 2):
            optional[f"video_{i}"] = ("VIDEO", {"tooltip": f"v{i} · 可含原声，外接音轨优先。"})
            optional[f"track_{i}"] = ("AUDIO", {"tooltip": f"覆盖视频 v{i} 的音轨，和视频共用一个编号。"})
        for i in (1, 2):
            optional[f"audio_{i}"] = ("AUDIO", {"tooltip": f"a{i} · 独立音频，单独编号。"})
        return {"required": {
            "order": ("STRING", {"default": "", "tooltip": "留空依次按图、视频、独立音频排列。"
                                 "也可填 v1,i1,a1,i2，需列全本节点已连接的素材。"}),
            "include_video_audio": ("BOOLEAN", {"default": True, "tooltip": "保留内嵌音轨。外接 track 总会生效。"}),
        }, "optional": optional}

    def assemble(self, order="", include_video_audio=True, references=None, **media):
        from .backend.references import (
            MAX_REFERENCE_IMAGES, append_audio_reference, append_image_references, append_video_reference,
        )

        if references is not None:
            _validate(references)
        for i in range(1,self._limits["video"]+1):
            if media.get(f"track_{i}") is not None and media.get(f"video_{i}") is None:
                raise ValueError(f"track_{i} 需要对应的 video_{i}。如需独立音频，请连接 audio_{i}。")

        connected = {}
        for prefix,count in self._limits.items():
            for i in range(1, count + 1):
                name = f"{prefix}_{i}"
                if media.get(name) is not None:
                    connected[f"{prefix[0]}{i}"] = name
        keys = _ordered_keys(order, connected)
        if not keys and references is None:
            raise ValueError("请连接图片、视频、独立音频或上游参考组。")

        # Reject an accidental long IMAGE sequence before converting it or decoding videos.
        n_images = sum(g.kind == "image" for g in references.groups) if references else 0
        for key in keys:
            value = media[connected[key]]
            if key.startswith("i") and getattr(value, "ndim", None) == 4:
                n_images += value.shape[0]
        if n_images > MAX_REFERENCE_IMAGES:
            raise ValueError(f"共有 {n_images} 张参考图，最多 {MAX_REFERENCE_IMAGES} 张。"
                             "若为连续帧，请改用参考视频输入。")

        bundle = references
        sources = ["上游"] * (len(bundle) if bundle else 0)
        for key in keys:
            name = connected[key]
            value = media[name]
            try:
                if key.startswith("i"):
                    bundle = append_image_references(value, previous=bundle)
                elif key.startswith("v"):
                    bundle = append_video_reference(
                        video=value, audio=media.get(f"track_{key[1:]}"),
                        include_video_audio=include_video_audio, previous=bundle,
                    )
                else:
                    bundle = append_audio_reference(value, previous=bundle)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{name} · {exc}") from exc
            added = len(bundle) - len(sources)
            sources.extend([name] if added == 1 else [f"{name}[{i + 1}]" for i in range(added)])
        return bundle, _report(bundle, sources)


# ASCII boundaries allow Chinese text immediately beside a reference. Prevent
# matching inside identifiers or rewriting the domain of an email address.
_TAG = re.compile(
    r"(?<![A-Za-z0-9_@.])@(?P<alias>image|figure|video|audio|ref|图|图片|视频|音频|参考)"
    r"(?P<n>[0-9]+)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_@])(?P<kind>ref|figure|video|audio)_(?P<num>[0-9]+)(?![A-Za-z0-9_])",
    re.IGNORECASE | re.ASCII,
)
_ALIASES = {"image": "figure", "图": "figure", "图片": "figure",
            "视频": "video", "音频": "audio", "参考": "ref"}


class T8MAGI2ReferencePrompt:
    CATEGORY = _CATEGORY
    FUNCTION = "resolve"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "report")
    DESCRIPTION = (
        "检查提示词并换成全局 ref_N 编号。@图1 是排列后的第一张图，@参考1 是第一组素材。"
        "配音轨跟随视频，不占独立音频编号。将 prompt 输出接文本编码的提示词输入。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": (_SOCKET,),
            "prompt": ("STRING", {"default": "", "multiline": True,
                                  "tooltip": "例如「@图1中的角色沿着@视频1的路线前进，背景是@图2」。"
                                             "也支持 ref_1、@Image1、@Video1、@Audio1、@Ref1。"}),
            "strict": ("BOOLEAN", {"default": True, "tooltip": "遇到不存在的编号时停止执行。关闭后保留原文并在报告中提示。"}),
        }}

    def resolve(self, references, prompt, strict=True):
        _validate(references)
        mapping = {}
        for ref, label, _ in _slots(references):
            mapping[ref] = mapping[label] = ref
        missing, used = [], set()

        def replace(match):
            kind = (match["alias"] or match["kind"]).lower()
            num = (match["n"] or match["num"]).lstrip("0") or "0"
            key = f"{_ALIASES.get(kind, kind)}_{num}"
            if key not in mapping:
                missing.append(match[0])
                return match[0]
            used.add(mapping[key])
            return mapping[key]

        resolved = _TAG.sub(replace, prompt)
        report = _report(references)
        if missing:
            warning = "提示词存在未连接的参考编号 " + "、".join(dict.fromkeys(missing))
            if strict:
                raise ValueError(f"{warning}\n{report}")
            report += "\n" + warning
        unused = [ref for ref, _, _ in _slots(references) if ref not in used]
        if unused:
            report += "\n未在提示词中点名，仍参与编码 " + "、".join(unused)
        return resolved, report


class T8MAGI2ReferenceInputs(T8MAGI2MultiReference):
    """Same per-type socket names as ComfyUI's MAGI-2 partner reference node."""
    _limits={"image":10,"video":5,"audio":5}
    FUNCTION="convert"
    RETURN_TYPES=(_SOCKET,"STRING","STRING")
    RETURN_NAMES=("references","prompt","report")
    DESCRIPTION=("本地接收官方多参工作流的素材。按图、视频、独立音频分组，"
                 "按已连接的同类素材依次编号，图片批次逐张计算。不会上传素材或请求 API。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "prompt":("STRING",{"default":"","multiline":True,
                                "tooltip":"保留官方提示词的 @Image1、@Video1、@Audio1 等标记。"}),
            "include_video_audio":("BOOLEAN",{"default":True,"tooltip":"保留视频内嵌声音，不占独立音频编号。"}),
        },"optional":{f"{prefix}_{i}":(prefix.upper(),)
                      for prefix,n in cls._limits.items() for i in range(1,n+1)}}

    def convert(self,prompt,include_video_audio=True,**media):
        if not isinstance(prompt,str) or not prompt.strip():
            raise ValueError("请提供多参提示词。")
        invalid=media.keys()-self.INPUT_TYPES()["optional"].keys()
        if invalid:
            raise ValueError("未知素材端口 "+", ".join(sorted(invalid)))
        bundle,_=self.assemble(include_video_audio=include_video_audio,**media)
        resolved,report=T8MAGI2ReferencePrompt().resolve(bundle,prompt,True)
        return bundle,resolved,report


class T8MAGI2ReferencePreview:
    CATEGORY = _CATEGORY
    FUNCTION = "preview"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "report")
    DESCRIPTION = "接 Preview Image 核对编号、视频首中尾画面和音频波形。只需 CPU，无需加载模型。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"references": (_SOCKET,)}}

    def preview(self, references):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        import torch

        _validate(references)
        cols = min(4, len(references))
        rows = (len(references) + cols - 1) // cols
        w, h = 288, 192
        sheet = Image.new("RGB", (cols * w, rows * h), "#101622")
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.load_default(size=15)
        except TypeError:  # Pillow 10.0
            font = ImageFont.load_default()

        def paste(frame, x, y, width):
            image = Image.fromarray(frame)
            scale = min(width / image.width, (h - 48) / image.height)
            size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            thumb = image.resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
            sheet.paste(thumb, (x + (width - thumb.width) // 2, y + (h - 48 - thumb.height) // 2))

        for i, (ref, label, group) in enumerate(_slots(references)):
            x, y = (i % cols) * w, (i // cols) * h
            draw.rounded_rectangle((x + 3, y + 3, x + w - 4, y + h - 4), 8, fill="#1A2537")
            title = f"{ref}  /  {label}"
            if group.kind == "image":
                paste(group.image, x + 9, y + 38, w - 18)
            elif group.kind == "video":
                frames = group.video_frames
                title += f"  {group.video_seconds:.1f}s" + (" + audio" if group.audio is not None else "")
                for j, frame in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
                    paste(frame, x + 9 + j * 91, y + 38, 88)
            else:
                title += f"  {group.audio_seconds:.1f}s"
                # Pool each channel separately so out-of-phase stereo remains visible.
                wav = group.audio.waveform.numpy()
                points = min(w - 24, wav.shape[-1])
                bins = np.arange(points, dtype=np.int64) * wav.shape[-1] // points
                peaks = np.maximum(np.maximum.reduceat(wav, bins, axis=-1),
                                   -np.minimum.reduceat(wav, bins, axis=-1)).max(axis=0)
                heights = np.rint(peaks * (60 / max(1e-7, float(peaks.max())))).astype(int)
                mid = y + 110
                for dx, height in enumerate(heights):
                    px = x + 12 + dx
                    draw.line((px, mid - height, px, mid + height), fill="#56D6B9")
            draw.text((x + 12, y + 11), title, fill="#E3EBF9", font=font)
        return torch.from_numpy(np.array(sheet)).unsqueeze(0).float().div_(255), _report(references)


NODE_CLASS_MAPPINGS = {
    cls.__name__: cls for cls in (T8MAGI2MultiReference, T8MAGI2ReferencePrompt, T8MAGI2ReferencePreview,
                                  T8MAGI2ReferenceInputs)
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "T8MAGI2MultiReference": "T8 MAGI-2 多参编排",
    "T8MAGI2ReferencePrompt": "T8 MAGI-2 参考提示词检查",
    "T8MAGI2ReferenceInputs": "T8 MAGI-2 官方多参输入 · 本地",
    "T8MAGI2ReferencePreview": "T8 MAGI-2 参考预览",
}
