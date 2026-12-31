"""Interoperability with MAGI-2 RefMods (magi2-refmod-1).

One PNG for Qwen and one pre-encoded Wan 2.2 image per selected slot.
No module imports, pickle payloads or user-supplied absolute paths.
"""
from __future__ import annotations

import io
import os
from pathlib import Path, PureWindowsPath
import re

from .references import (MAX_REFERENCE_IMAGES, ReferenceBundle, ReferenceGroup, ReferenceLatents,
                         check_limits, split_groups, validate_reference_latents)


FORMAT = "magi2-refmod-1"
EMPTY = "(请将 MAGI-2 RefMod 放入 models/magi2_refmods 后刷新)"
_MAX_HEADER = 2 * 1024**2
_MAX_PNG = 16 * 1024**2
_MAX_SIDE = 2048
_MAX_LATENT = (2048 // 16) ** 2
_MAX_FILE = _MAX_HEADER + MAX_REFERENCE_IMAGES * (_MAX_PNG + _MAX_LATENT * 48 * 4) + 8


def folders():
    try:
        import folder_paths
    except ModuleNotFoundError:
        return ()
    try:
        extra = folder_paths.get_folder_paths("magi2_refmods")
    except (KeyError, AttributeError):
        extra = ()
    return tuple(dict.fromkeys(Path(p).resolve() for p in
                               (*extra, Path(folder_paths.models_dir) / "magi2_refmods")))


def _key(name):
    if not isinstance(name, str) or not name or len(name) > 4096:
        raise ValueError("请选择 models/magi2_refmods 内的文件。")
    parts = name.replace("\\", "/").split("/")
    if (PureWindowsPath(name).anchor or any(x in ("", ".", "..") or ":" in x or
            x.endswith((".", " ")) or any(ord(c)<32 for c in x) for x in parts)
            or not parts[-1].lower().endswith(".safetensors")):
        raise ValueError("请使用角色参考包列表中的相对文件名。")
    return "/".join(parts)


def _resolve(name, roots):
    key = _key(name)
    for root in roots:
        try:
            path = (root / key).resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if path.is_relative_to(root) and path.is_file() and path.suffix.lower()==".safetensors":
            return path
    raise ValueError("找不到角色参考包。请确认 models/magi2_refmods 路径后刷新列表。")


def names():
    found = set()
    for base in folders():
        for root, dirs, files in os.walk(base, followlinks=False):
            here = Path(root)
            dirs[:] = [d for d in dirs if not d.startswith(".") and not (here/d).is_symlink()
                       and not getattr(here/d, "is_junction", lambda: False)()]
            for name in files:
                if name.lower().endswith(".safetensors") and not name.startswith("."):
                    key = (here / name).relative_to(base).as_posix()
                    try:
                        _resolve(key, (base,))
                    except (ValueError, OSError, RuntimeError):
                        continue
                    found.add(key)
    return sorted(found, key=lambda s:(s.casefold(), s)) or [EMPTY]


def stamp(name):
    path = _resolve(name, folders())
    s = path.stat()
    return (str(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)


def selection(value, count):
    if not isinstance(value,str) or len(value)>1024:
        raise ValueError("选图编号过长或无效。")
    if not value.strip():
        return tuple(range(count))
    parts = re.split(r"[,，\s]+", value.strip())
    if not all(re.fullmatch(r"[1-9][0-9]?", p) for p in parts):
        raise ValueError("选图编号从 1 开始。用逗号分隔，留空表示全部。")
    order = tuple(int(p)-1 for p in parts)
    if len(set(order)) != len(order) or max(order)>=count:
        raise ValueError(f"选图编号须在 1 至 {count} 之间且不能重复。")
    return order


def _checked_previous(bundle, latents):
    if bundle is None and latents is None:
        return ReferenceBundle(), ReferenceLatents(audio_normalized=False)
    if not (isinstance(bundle,ReferenceBundle) and isinstance(latents,ReferenceLatents)):
        raise ValueError("追加参考时请将同一组 references 与 ref_latents 一起连接。")
    check_limits(bundle.groups)
    check_images, check_videos, check_audios, parents = split_groups(bundle.groups)
    if (tuple(map(len,(check_images,check_videos,check_audios))) !=
            tuple(map(len,(latents.images,latents.videos,latents.audios))) or list(latents.audio_parents)!=parents):
        raise ValueError("上游参考素材与编码的数量、类型或音视频配对不一致。")
    validate_reference_latents(latents)
    return bundle, latents


def _read_pair(f, index):
    import numpy as np
    from PIL import Image
    ikey, lkey = f"image.{index}", f"latent.{index}"
    im, z = f.get_slice(ikey), f.get_slice(lkey)
    p, q = im.get_shape(), z.get_shape()
    if len(p)!=1 or im.get_dtype()!="U8" or not 0<p[0]<=_MAX_PNG:
        raise ValueError(f"第 {index+1} 张参考图片数据不符合 RefMod 格式。")
    if (len(q)!=4 or tuple(q[:2])!=(48,1) or min(q[2:])<1 or q[2]*q[3]>_MAX_LATENT or
            z.get_dtype() not in ("F16","BF16","F32")):
        raise ValueError(f"第 {index+1} 张必须带有有效的 48 通道 Wan 2.2 图片潜变量。")
    raw = f.get_tensor(ikey).numpy().tobytes()
    with Image.open(io.BytesIO(raw),formats=("PNG",)) as image:
        if max(image.size)>_MAX_SIDE or getattr(image,"is_animated",False):
            raise ValueError("角色参考图须为最长边不超过 2048 的单帧 PNG。")
        rgb = np.array(image.convert("RGB"),dtype=np.uint8,copy=True)
    return ReferenceGroup(kind="image",image=rgb), f.get_tensor(lkey).clone()


def read(name, picks="", position="append", references=None, ref_latents=None):
    from safetensors import safe_open
    if position not in ("append","prepend"):
        raise ValueError("参考位置请选择 append 或 prepend。")
    before, latents = _checked_previous(references,ref_latents)
    version = stamp(name)
    path = Path(version[0])
    if not 8 < version[1] <= _MAX_FILE:
        raise ValueError("角色参考包长度无效。")
    with path.open("rb") as stream:
        header_bytes = int.from_bytes(stream.read(8),"little")
    if not 0 < header_bytes <= min(_MAX_HEADER,version[1]-8):
        raise ValueError("角色参考包的 safetensors 文件头无效。")
    with safe_open(path,framework="pt",device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format")!=FORMAT:
            raise ValueError("请选择 MAGI-2 RefMod。H3 参考包和 LoRA 使用不同格式。")
        if not re.fullmatch(r"[1-9][0-9]?",meta.get("count","")):
            raise ValueError("角色参考包的图片数量字段无效。")
        count = int(meta["count"])
        if count>MAX_REFERENCE_IMAGES or set(f.keys())!={f"{kind}.{i}" for i in range(count)
                                                          for kind in ("image","latent")}:
            raise ValueError("图片数量、名称或图片与潜变量配对不符合 MAGI-2 RefMod 规范。")
        order = selection(picks,count)
        if len(order)+len(latents.images)>MAX_REFERENCE_IMAGES:
            raise ValueError(f"图片合计不能超过 {MAX_REFERENCE_IMAGES} 张，请减少选图数量。")
        groups, images = zip(*(_read_pair(f,i) for i in order))
    if stamp(name)!=version:
        raise RuntimeError("读取时角色参考包被更换，请重新运行。")
    sources = [f"包内图 {i+1}" for i in order]
    def merge(old,new):
        return list(new)+list(old) if position=="prepend" else list(old)+list(new)
    full = ReferenceBundle(tuple(merge(before.groups,groups)))
    result = ReferenceLatents(images=merge(latents.images,images),videos=list(latents.videos),
                              audios=list(latents.audios),audio_parents=list(latents.audio_parents),
                              audio_normalized=latents.audio_normalized)
    check_limits(full.groups)
    validate_reference_latents(result)
    return full, result, merge(["已接入"]*len(before), sources)


def output_name(title):
    if not isinstance(title,str) or not 1<=len(title)<=96 or title!=title.strip() or title.startswith("."):
        raise ValueError("请填写 1 到 96 位的角色参考包名称，不要带目录。")
    file = title if title.lower().endswith(".safetensors") else title+".safetensors"
    if (any(c in file for c in '<>:"/\\|?*') or file.split(".")[0].strip().upper() in
            {"CON","PRN","AUX","NUL","CONIN$","CONOUT$",
             *(prefix+i for prefix in ("COM","LPT") for i in "0123456789¹²³")}):
        raise ValueError("角色参考包名称包含路径、保留字或非法字符。")
    return _key(file)


def export(title, references, ref_latents, *, enabled=False):
    """Publish via an exclusive create. Existing files are never replaced."""
    import tempfile
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    file = output_name(title)
    refs,z = _checked_previous(references,ref_latents)
    if not refs or any(group.kind!="image" for group in refs.groups):
        raise ValueError("角色参考包只保存图片。请先编码图片组，加载后再接入视频或音频。")
    for group,tensor in zip(refs.groups,z.images):
        shape=group.image.shape
        if (len(shape)!=3 or shape[2]!=3 or not 0<min(shape[:2]) or max(shape[:2])>_MAX_SIDE
                or str(group.image.dtype)!="uint8"):
            raise ValueError("请将参考图最长边缩放到 2048 以内再编码。")
        if tensor.dtype not in (torch.bfloat16,torch.float16,torch.float32) or tensor.shape[2]*tensor.shape[3]>_MAX_LATENT:
            raise ValueError("不支持当前参考图潜变量的精度或尺寸。")
    if enabled is not True:
        return f"尚未写入。{len(refs)} 张图片合计 {z.token_count()} 个视觉位置。开启 enabled 后保存原图和编码。"
    import folder_paths
    folder = Path(folder_paths.models_dir)/"magi2_refmods"
    folder.mkdir(parents=True,exist_ok=True)
    folder = folder.resolve(strict=True)
    target = folder/file
    # Do not create a shadowed copy when another configured search root
    # already has a package with this name.
    if any(os.path.lexists(p/file) for p in folders()):
        raise FileExistsError("已存在同名参考包。请更换名称，原文件将保留。")
    contents={}
    for i,(group,tensor) in enumerate(zip(refs.groups,z.images)):
        png=io.BytesIO()
        Image.fromarray(group.image).save(png,format="PNG")
        contents[f"image.{i}"]=torch.frombuffer(bytearray(png.getvalue()),dtype=torch.uint8)
        contents[f"latent.{i}"]=tensor.detach().to(device="cpu",copy=True).contiguous()
    with tempfile.NamedTemporaryFile(dir=folder,prefix=".t8-ref-",suffix=".part",delete=False) as handle:
        pending=Path(handle.name)
    try:
        save_file(contents,str(pending),metadata={
            "format":FORMAT,"count":str(len(refs)),"name":target.stem,"size":"0","description":""})
        if os.name=="nt":
            os.rename(pending,target)  # Windows raises FileExistsError for an occupied destination.
        else:
            os.link(pending,target)
    finally:
        pending.unlink(missing_ok=True)
    return f"已保存 {file}。共 {len(refs)} 张，{z.token_count()} 个视觉位置。刷新列表后可在加载角色参考包节点中选择。"
