"""Pool decoder weights among sibling ComfyUI VAE objects.

Lifetime follows references to the VAE outputs of one loader node. ComfyUI
owns placement and offloading of the models. No sample or output cache.
"""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import os
from pathlib import Path
from threading import RLock
import weakref

import torch


def _stamp(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def _inputs(kind, root):
    if kind == "video":
        return root, (_stamp(root / "config.json"), _stamp(root / "model.safetensors"))
    if kind != "audio":
        raise ValueError("Unknown MAGI-2 decoder")
    filename = root / "pretrained_weight" / "ear_vae_44k.pyt" if root.is_dir() else root
    return filename, (_stamp(filename),)


def _host():
    try:
        from comfy import model_management as mm
        from comfy.model_patcher import ModelPatcher
        if "force_full_load" in inspect.signature(mm.load_models_gpu).parameters:
            return mm, ModelPatcher
    except (ImportError, AttributeError, ValueError, TypeError):
        pass
    return None


class DecoderPool:
    """The loader keeps weak references only. Each output retains its lease."""
    def __init__(self):
        self._entries = weakref.WeakValueDictionary()
        self._lock = RLock()

    def attach(self, kind, wrapper):
        key = (kind, Path(wrapper.path).absolute())
        with self._lock:
            slot = self._entries.get(key)
            if slot is None:
                slot = self._entries[key] = _Entry(*key)
            slot.clients.add(wrapper)
            wrapper.shared_decoder = slot


class _Entry:
    def __init__(self, kind, path):
        self.kind = kind
        self.path = path
        self.clients = weakref.WeakSet()
        self.params = self.patcher = None
        self.lock = RLock()

    @contextmanager
    def borrow(self, device, interrupt):
        # Single-output workflows use the original direct decoder. The
        # optional pool activates only when multiple VAEs share the weights.
        with self.lock:
            if self.patcher is None and len(self.clients) < 2:
                yield {}
                return
            host = _host()
            if host is None:
                yield {}
                return
            mm, patcher = host
            from .media import decoder_dtype
            device = torch.device(device)
            dtype = decoder_dtype(device) if self.kind == "video" else torch.float32
            offload = mm.vae_offload_device() if hasattr(mm, "vae_offload_device") else torch.device("cpu")
            filename, stamp = _inputs(self.kind, self.path)
            params = device, dtype, offload, filename, stamp
            interrupt()
            if self.patcher is None or self.params != params:
                self.patcher = self.params = None
                if self.kind == "video":
                    from .turbo_vaed import load_decoder
                    decoder = load_decoder(filename, offload, dtype)
                else:
                    from .ear_vae import load_decoder
                    decoder = load_decoder(filename, offload)
                if _inputs(self.kind, self.path) != (filename, stamp):
                    raise RuntimeError("MAGI-2 解码权重在加载时发生变化，请重新载入。")
                self.patcher = patcher(decoder, load_device=device, offload_device=offload)
                self.params = params
            try:
                mm.load_models_gpu([self.patcher], memory_required=4 * 1024**3, force_full_load=True)
                interrupt()
                yield {"decoder": self.patcher.model}
            except BaseException:
                self.patcher = self.params = None
                raise


@contextmanager
def borrow(wrapper, device, interrupt):
    entry = getattr(wrapper, "shared_decoder", None)
    # Let ComfyUI evict both decoders normally. Use the original path for
    # standalone results, older hosts and backends without CUDA coverage.
    default = "1" if torch.device(device).type=="cuda" and not torch.version.hip else "0"
    if entry is None or os.getenv("MAGI2_T8_REUSE_VAE", default) != "1":
        yield {}
    else:
        with entry.borrow(device, interrupt) as options:
            yield options
