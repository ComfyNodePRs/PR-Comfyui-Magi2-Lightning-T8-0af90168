"""Lossless in-memory expert cache, separate from optional on-disk packs."""
from dataclasses import dataclass
import logging

import torch

from . import t8_entropy as codec

log = logging.getLogger(__name__)
_ROWS = 128


@dataclass
class Bank:
    chunks: list
    stride: int
    nbytes: int

    def interval(self, lo, hi):
        """Slice compressed bytes and rebase the index. Both outputs live on CPU."""
        data, indices = [], []
        cells = self.stride // codec.RAW
        count = 0
        while lo < hi:
            chunk, cursor = divmod(lo,_ROWS)
            payload, table = self.chunks[chunk]
            rows = min(hi-lo,_ROWS-cursor)
            start, stop = cursor*cells,(cursor+rows)*cells
            p, q = int(table[start]),int(table[stop])
            data.append(payload[p:q])
            indices.append(table[start:stop] - p + count)
            count += q-p
            lo += rows
        indices.append(torch.tensor([count],dtype=torch.int32,device="cpu"))
        return (data[0] if len(data)==1 else torch.cat(data)), torch.cat(indices)


def eligible(value, remaining, headroom):
    return (value.device.type == "cpu" and value.ndim == 3 and value.shape[0] == 4096
            and value.dtype in (torch.int8, torch.uint8) and value.is_contiguous()
            and value.nbytes//4096 in (524288,1048576)
            and value.nbytes * .76 <= remaining and value.nbytes * 2 <= headroom
            and hasattr(torch.cuda,"_compile_kernel") and not torch.version.hip)


@torch.inference_mode()
def compress(cpu, device, budget):
    """Verify every encoded byte before making an in-memory bank discoverable."""
    chunks = []
    size = 0
    stride = cpu[0].nbytes
    for rows in cpu.split(_ROWS):
        data = rows.to(device)
        packed, offsets = codec.encode(data)
        output = torch.empty_like(data)
        error = torch.zeros(1,dtype=torch.int32,device=device)
        codec.decode_into(packed,offsets,output,error)
        if error.item() or not torch.equal(data, output):
            raise ValueError("MAGI-2 RAM compression failed round-trip verification")
        size += packed.nbytes + offsets.nbytes
        if size > budget or (not chunks and size * len(cpu)/len(rows) > budget*1.02):
            return None
        chunks.append((packed.cpu(),offsets.cpu()))
        del data, packed, offsets, output, error
    return Bank(chunks,stride,size)


def read_groups(banks, groups, specs, span):
    out, adjusted = [], []
    for bank, group, files in zip(banks,groups,specs):
        if bank.packed_cpu is not None:
            packet, ix = bank.packed_cpu.interval(*span)
            out.append([packet,group[1],ix])
            adjusted.append([None,files[1],None] if files else None)
        else:
            out.append(group)
            adjusted.append(files)
    return tuple(out),tuple(adjusted)


def decode_groups(reader, groups, staged):
    copies, event = staged
    result = []
    with torch.cuda.device(reader.device), torch.cuda.stream(reader.stream):
        if reader._codec_error is None:
            reader._codec_error = torch.zeros(1,dtype=torch.int32,device=reader.device)
        for src, dst in zip(groups,copies):
            if len(dst)==3:
                packet, scale, ix = dst
                out = torch.empty_like(src[0],device=reader.device)
                codec.decode_into(packet,ix,out,reader._codec_error)
                result.append([out,scale])
            else:
                result.append(dst)
        reader._last_codec = reader.stream.record_event()
        return tuple(result),reader._last_codec
