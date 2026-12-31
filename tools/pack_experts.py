"""Build opt-in, exact GPU-decodable MAGI-2 expert caches for selected layers.

The original checkpoint is opened read-only. Inference uses a cache only
when MAGI2_T8_PACK_DIR points to it. Do not move, rename or edit the input
weights, the index or the cache files between packing and verification.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import t8_entropy as codec, t8_io, t8_pack as pack, weights

MIB = 1024**2
CHUNK = 64 * MIB


def layer_list(value):
    if value == "all":
        return list(range(2, 38))
    chosen = []
    for item in value.split(","):
        lo, _, hi = item.partition("-")
        if not lo.isdigit() or (hi and not hi.isdigit()):
            raise ValueError("Use layer numbers, ranges or all")
        end = int(hi or lo)
        if not 2 <= int(lo) <= end < 38:
            raise ValueError("ConvRot expert layers are numbered 2 through 37")
        chosen += range(int(lo), end + 1)
    return sorted(set(chosen))


def verify(source, folder):
    data, ix, info = pack.names(folder, source)
    pack.metadata(pack.identity(source), pack.identity(data), pack.identity(ix), pack.identity(info))
    expected = json.loads(info.read_text(encoding="utf8"))["pack_sha256"]
    digest = sha256()
    with data.open("rb") as f:
        for chunk in iter(lambda:f.read(8*MIB), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Damaged compressed weights")
    return data.stat().st_size


@torch.inference_mode()
def build_layer(source, folder, layer, device, interrupt=lambda:None):
    path = Path(source)
    targets = pack.names(folder,path)
    if any(p.exists() for p in targets):
        raise FileExistsError(f"Output already present for {path.name}. Verify it or choose a new directory.")
    original = pack.identity(path)
    st = path.stat()
    offsets = weights._tensor_offsets(str(path),st.st_size,st.st_mtime_ns)
    planes = []
    with safe_open(path,framework="pt",device="cpu") as f:
        for name, stride in zip(pack.PLANES,(MIB,MIB//2)):
            key = f"block.layers.{layer}.mlp.moe_mlp.{name}"
            meta = json.loads(bytes(f.get_tensor(key+".comfy_quant").tolist()))
            start, end = offsets[key+".weight"]
            if (meta.get("format") != "convrot_w4a4" or meta.get("num_experts") != 4096
                    or end - start != 4096*stride):
                raise ValueError(f"Unexpected ConvRot layout for {key}")
            planes.append(dict(name=name,rows=4096,stride=stride,offset=start))
    if shutil.disk_usage(folder).free < 7*1024**3:
        raise OSError("Insufficient space to build another layer")
    size = CHUNK + 4096
    owner = torch.empty(size+4095,device="cpu",dtype=torch.uint8,pin_memory=True)
    lead = (-owner.data_ptr())&4095
    slab = owner[lead:lead+size]
    reader = t8_io.WindowsShard(path,st,"windows_nvme")
    digest = sha256()
    indexes = []
    cursor = 0
    with tempfile.TemporaryDirectory(dir=folder,prefix="t8pack-") as tmp:
        partial = Path(tmp)/"weights"
        try:
            with partial.open("xb") as f:
                for plane in planes:
                    indexes.append(np.array([cursor],dtype="<i8"))
                    for first in range(0,plane["rows"]*plane["stride"],CHUNK):
                        interrupt()
                        sector = t8_io.sector_window(0,CHUNK,plane["offset"]+first,st.st_size)
                        if sector is None:
                            raise ValueError("Expected a complete aligned expert range")
                        offset,start,pos,count = sector
                        reader.read_many(memoryview(slab.numpy()),[(start,count,pos)])
                        x = slab[offset:offset+CHUNK].to(device)
                        packed,ix = codec.encode(x)
                        decoded = torch.empty_like(x)
                        error = torch.zeros(1,dtype=torch.int32,device=device)
                        codec.decode_into(packed,ix,decoded,error)
                        if error.item() or not torch.equal(x, decoded):
                            raise RuntimeError("The lossless decoder failed its byte-for-byte self test")
                        view = memoryview(packed.cpu().numpy())
                        if f.write(view) != len(view):
                            raise OSError("Short cache write")
                        digest.update(view)
                        indexes.append(ix[1:].cpu().numpy().astype("<i8")+cursor)
                        cursor += len(view)
                        del view, decoded, packed, ix, x, error
                pad = bytes((-cursor)&4095)
                f.write(pad)
                digest.update(pad)
                f.flush()
                os.fsync(f.fileno())
        finally:
            reader.close()
        if pack.identity(path) != original:
            raise RuntimeError("Source changed while building the cache")
        index = Path(tmp)/"offsets"
        raw = np.concatenate(indexes).astype("<i8",copy=False).tobytes()
        index.write_bytes(raw)
        # Hard links publish complete files without replacing other users' files.
        # The descriptor is published last. Incomplete caches cannot be selected.
        data, idx, descriptor = targets
        os.link(partial, data)
        created = [(data,partial)]
        try:
            os.link(index, idx)
            created.append((idx,index))
            params = dict(version=pack.VERSION,block=codec.RAW,source=original,header=pack.fingerprint(path),
                          packed=pack.identity(data),index=pack.identity(idx),planes=planes,
                          index_sha256=sha256(raw).hexdigest(),pack_sha256=digest.hexdigest())
            desc = Path(tmp)/"descriptor"
            desc.write_text(json.dumps(params,indent=2),encoding="utf8")
            if pack.identity(path) != original:
                raise RuntimeError("Source changed before cache publication")
            os.link(desc,descriptor)
        except BaseException:
            for destination,temporary in reversed(created):
                if destination.exists() and destination.samefile(temporary):
                    destination.unlink()
            raise
    total = data.stat().st_size + idx.stat().st_size
    print(f"Layer {layer} packed and decoded exactly, {total/1024**3:.3f} GiB, {total/(6*1024**3):.2%}",flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--layers",required=True,help="e.g. 6,9-12 or all")
    parser.add_argument("--verify",action="store_true",help="Check complete output digests without loading CUDA")
    args = parser.parse_args()
    chosen = layer_list(args.layers)
    paths = weights.inspect_checkpoint(args.model)
    folder = args.output.resolve()
    if not args.verify:
        if os.name != "nt" or not torch.cuda.is_available() or not hasattr(torch.cuda,"_compile_kernel"):
            raise RuntimeError("Packing requires Windows and CUDA PyTorch with NVRTC kernel support")
        folder.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    for i in chosen:
        if args.verify:
            print(f"Layer {i} checksum OK ({verify(paths[i+1],folder)} bytes)",flush=True)
        else:
            build_layer(paths[i+1],folder,i,torch.device("cuda",torch.cuda.current_device()))
    print(f"Completed {len(chosen)} layer(s) in {time.perf_counter()-started:.1f} seconds")


if __name__ == "__main__":
    main()
