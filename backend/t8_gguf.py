"""Decode packed GGML blocks directly into Qwen's destination tensor."""
import logging
import os

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_log = logging.getLogger(__name__)
_failed = set()
# Number of stored bytes and decoded weights in one complete GGML block.
_BLOCKS = {"Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256), "Q8_0": (34, 32)}
_ROWS = 16


if triton is not None:
    @triton.jit
    def _decode_rows(Raw, Out, row_count, KIND: tl.constexpr, ROWS: tl.constexpr):
        # Each lane of the second axis decodes one value in a 32-weight group.
        # Clamp only the read addresses of a partial CTA. Its extra stores are masked.
        dst = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        src = tl.minimum(dst, row_count - 1)
        col = tl.arange(0, 32)
        if KIND == "Q8_0":
            base = Raw + src * 34
            dptr = base
        elif KIND == "Q6_K":
            base = Raw + (src // 8) * 210
            dptr = base + 208
        elif KIND == "Q5_K":
            base = Raw + (src // 8) * 176
            dptr = base
        else:
            base = Raw + (src // 8) * 144
            dptr = base
        # Read the little-endian half as bytes to allow unaligned GGUF row slices.
        bits = tl.load(dptr).to(tl.int32) | (tl.load(dptr + 1).to(tl.int32) << 8)
        d = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        group = src % 8
        if KIND == "Q8_0":
            byte = tl.load(base[:, None] + 2 + col[None, :]).to(tl.int32)
            result = d[:, None] * ((byte ^ 128) - 128).to(tl.float32)
        elif KIND == "Q6_K":
            # Two banks per superblock. Within each bank the low nibbles
            # pair groups 0/2 and 1/3, the high plane covers all four groups.
            low = base + (group // 4) * 64 + (group % 2) * 32
            high = base + 128 + (group // 4) * 32
            lo = tl.load(low[:, None] + col[None, :]).to(tl.int32)
            hi = tl.load(high[:, None] + col[None, :]).to(tl.int32)
            ql = (lo >> (((group // 2) % 2) * 4)[:, None]) & 15
            qh = (hi >> ((group % 4) * 2)[:, None]) & 3
            codes = (ql | (qh << 4)) - 32
            s = tl.load((base + 192 + group * 2)[:, None] + (col // 16)[None, :]).to(tl.int32)
            scale = d[:, None] * ((s ^ 128) - 128).to(tl.float32)
            result = scale * codes.to(tl.float32)
        else:
            # Q4_K and Q5_K use eight 6-bit scale/minimum pairs in 12 bytes.
            mbits = tl.load(base + 2).to(tl.int32) | (tl.load(base + 3).to(tl.int32) << 8)
            dm = mbits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            meta = base + (group % 4)
            a = tl.load(meta + 4).to(tl.int32)
            b = tl.load(meta + 8).to(tl.int32)
            tail = tl.load(meta + 12).to(tl.int32)
            sc = tl.where(group < 4, a & 63, (tail & 15) | ((a >> 6) << 4))
            mn = tl.where(group < 4, b & 63, (tail >> 4) | ((b >> 6) << 4))
            scale = d * sc.to(tl.float32)
            minimum = dm * mn.to(tl.float32)
            if KIND == "Q5_K":
                low = base + 48 + (group // 2) * 32
            else:
                low = base + 16 + (group // 2) * 32
            byte = tl.load(low[:, None] + col[None, :]).to(tl.int32)
            codes = (byte >> ((group % 2) * 4)[:, None]) & 15
            if KIND == "Q5_K":
                high = tl.load(base[:, None] + 16 + col[None, :]).to(tl.int32)
                codes = codes | (((high >> group[:, None]) & 1) << 4)
            result = scale[:, None] * codes.to(tl.float32) - minimum[:, None]
        tl.store(Out + dst[:, None] * 32 + col[None, :], result, mask=dst[:, None] < row_count)


def _compatible(packed, kind, target):
    if (kind not in _BLOCKS or packed.dtype != torch.uint8
            or target.dtype not in (torch.bfloat16, torch.float32)
            or packed.device != target.device or target.requires_grad
            or not packed.is_contiguous() or not target.is_contiguous()
            or not 0 < target.numel() < 2**31 - _ROWS * 32):
        return False
    size, width = _BLOCKS[kind]
    return (target.numel() % width == 0 and packed.numel() == target.numel() // width * size
            and packed.untyped_storage().data_ptr() != target.untyped_storage().data_ptr())


def _launch(packed, kind, target):
    rows = target.numel() // 32
    with torch.cuda.device(target.device):
        _decode_rows[(triton.cdiv(rows, _ROWS),)](
            packed, target, rows, kind, _ROWS, num_warps=4, enable_fp_fusion=False,
        )


def try_unpack_gguf(packed, kind, target):
    """Return True after writing a BF16 or FP32 target. False requests the existing decoder."""
    if (triton is None or not target.is_cuda or torch.version.hip
            or (target.device, kind, target.dtype) in _failed
            or os.environ.get("MAGI2_T8_GGUF_FUSED", "1").strip().lower() in ("0", "false", "off", "no")
            or os.environ.get("TRITON_INTERPRET") == "1"
            or not _compatible(packed, kind, target)
            or torch.cuda.get_device_capability(target.device)[0] < 8):
        return False
    try:
        _launch(packed, kind, target)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed.add((target.device, kind, target.dtype))
        _log.warning("T8 GGUF %s decode failed on %s, using the PyTorch decoder. %s",
                     kind, target.device, exc)
        return False
