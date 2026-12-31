"""Opt-in, local, sample-specific checkpoints between complete Euler steps."""
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from .t8_checkpoint import index_file

log = logging.getLogger(__name__)


def checkpoint_path(root, files, text, first, refs, settings):
    folder = os.environ.get("MAGI2_T8_RESUME_DIR")
    if not folder:
        return None
    from .t8_lora_runtime import _ACTIVE
    key = hashlib.sha256()
    def record(x):
        key.update(repr(x).encode("utf-8") + b"\0")
    def tensor(x):
        if x is None:
            record(None)
            return
        record((x.shape, x.dtype))
        key.update(x.detach().cpu().contiguous().view(torch.uint8).numpy())
    record(("MAGI2-T8-Euler-1", torch.__version__, settings, os.getenv("MAGI2_T8_SPARSE_CENTROIDS", "1")))
    for p in [index_file(root), *(files or sorted(Path(root).glob("*.safetensors")))]:
        p = Path(p)
        st = p.stat()
        record((str(p.resolve()), st.st_size, st.st_mtime_ns))
    tensor(text)
    tensor(first)
    record(refs.audio_parents)
    for group in (refs.audios,refs.images,refs.videos):
        record(len(group))
        for t in group:
            tensor(t)
    state = _ACTIVE.get()
    if state:
        for name, pairs in sorted(state[0].items()):
            record(name)
            for a,b,s in pairs:
                record(s)
                tensor(a)
                tensor(b)
    path = Path(folder).expanduser().resolve()
    path.mkdir(exist_ok=True,parents=True)
    return path / (key.hexdigest() + ".safetensors")


def _counters():
    from .t8_attention import _COUNTERS
    from .t8_int4 import _profile
    from .t8_lora_runtime import _ACTIVE
    state = _ACTIVE.get()
    return (_COUNTERS.get(), _profile.get(), state[2] if state else None)


def save(path, video, audio, times):
    if path is None:
        return
    counts = [{k:v for k,v in (g or {}).items() if type(v) is int} for g in _counters()]
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        save_file({"video":video.detach().cpu().contiguous(), "audio":audio.detach().cpu().contiguous()},
                  str(tmp), metadata={"key":path.stem,"times":json.dumps(times),"counts":json.dumps(counts)})
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(path, video, audio, steps):
    if path is None or not path.is_file():
        return []
    with safe_open(path,framework="pt",device="cpu") as f:
        meta=f.metadata()
        times=json.loads(meta["times"])
        counts=json.loads(meta["counts"])
        if meta["key"]!=path.stem or not 0 < len(times) < steps:
            raise ValueError("Invalid MAGI-2 resume metadata")
        for name,dst in (("video",video), ("audio",audio)):
            src=f.get_tensor(name)
            if dst.shape!=src.shape or dst.dtype!=src.dtype or not torch.isfinite(src).all().item():
                raise ValueError("Invalid MAGI-2 resume tensor")
            dst.copy_(src)
    for old, current in zip(counts,_counters()):
        if current:
            for name,value in old.items():
                if name in current and type(value) is int:
                    current[name]=value
    log.info("T8 MAGI-2 resumed after %d/%d complete steps",len(times),steps)
    return times
