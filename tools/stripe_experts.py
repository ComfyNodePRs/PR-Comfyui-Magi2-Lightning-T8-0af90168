"""Create or verify partial MAGI-2 replicas on another SSD. Input is read-only."""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend import t8_stripe as stripe

MIB = 1024**2


def verify(source, folder, *, rows=False):
    if rows:
        from backend import t8_row_lane as hot
        doc, target, _, _ = hot.descriptor(folder, source)
    else:
        doc, target, _ = stripe.descriptor(folder, source)
    d = sha256()
    with target.open('rb') as f:
        for block in iter(lambda:f.read(8*MIB), b''):
            d.update(block)
    if d.hexdigest() != doc["sha256"]:
        raise ValueError(f"The second SSD copy of {source.name} failed verification")
    return target.stat().st_size


def _read_slices(source, writer, period, width, check, spans=None):
    st = source.stat()
    direct = stripe.WindowsShard(source, st, "windows_nvme")
    if spans is None:
        total = stripe.capacity(st.st_size, period, width)
        spans = ((i*period,i*period+min(width,total-i*width)) for i in range((total+width-1)//width))
    amount = 64*MIB
    owner = bytearray(amount+4095)
    shift = (-ctypes.addressof(ctypes.c_ubyte.from_buffer(owner)))&4095
    view = memoryview(owner)[shift:shift+amount]
    digest = sha256()
    try:
        def batches():
            reads, used = [], 0
            for start, end in spans:
                while start < end:
                    n = min(end-start,amount-used)
                    reads.append((used,n,start))
                    start += n
                    used += n
                    if used == amount or len(reads) == 512:
                        yield reads,used
                        reads,used = [],0
            if reads:
                yield reads,used
        for reads, length in batches():
            check()
            if direct.overlapped:
                direct.read_many(view, reads)
            else:
                for start, nbytes, pos in reads:
                    direct.readinto(view[start:start+nbytes], pos)
            digest.update(view[:length])
            if writer.write(view[:length]) != length:
                raise OSError("Incomplete secondary file")
    finally:
        direct.close()
    return digest.hexdigest()


def build(source, folder, period=8*MIB, width=MIB, *, check=lambda:None, reserve=4*1024**3, rows=None):
    source = Path(source)
    folder = Path(folder)
    from backend import t8_row_lane as hot
    targets = (hot if rows is not None else stripe).paths(folder,source)
    if any(p.exists() for p in stripe.paths(folder,source)+hot.paths(folder,source)):
        raise FileExistsError(f"{source.name} already has a local stripe. Use --verify or select a new folder.")
    original = stripe.identity(source)
    if original[0] == folder.stat().st_dev:
        raise ValueError("Specify a second SSD independent from the checkpoint")
    spans = hot.plan(source,rows,source.stat()) if rows is not None else None
    length = (sum(b-a for a,b in spans) if spans is not None else stripe.capacity(original[2],period,width))
    if length == 0 or length+reserve > shutil.disk_usage(folder).free:
        raise OSError(f"Insufficient space on secondary SSD or empty file: {length} bytes required")
    with tempfile.TemporaryDirectory(dir=folder,prefix="t8lane-") as tmp:
        partial = Path(tmp)/"replica"
        with partial.open("xb") as dst:
            digest = _read_slices(source,dst,period,width,check,spans)
        if partial.stat().st_size != length or stripe.identity(source) != original:
            raise OSError("Source changed during copy or incomplete replica")
        meta = Path(tmp)/"manifest"
        doc = dict(version=stripe.FORMAT, source=original,replica=stripe.identity(partial),sha256=digest)
        if rows is not None:
            doc.update(version=hot.FORMAT,rows=rows)
            doc["index"] = hot.index_check(doc)
        else:
            doc.update(period=period,width=width)
        meta.write_text(json.dumps(doc,indent=2),encoding="utf-8")
        # Publish a manifest only after the on-disk data has been read back.
        checksum = sha256()
        with partial.open("rb") as f:
            for chunk in iter(lambda:f.read(8*MIB),b""):
                check()
                checksum.update(chunk)
        if checksum.hexdigest() != digest or stripe.identity(source) != original:
            raise ValueError("Secondary replica failed readback verification")
        os.link(partial,targets[0])
        try:
            os.link(meta,targets[1])
        except BaseException:
            if targets[0].samefile(partial):
                targets[0].unlink()
            raise
    return length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--layers",required=True,help="e.g. 8-11,17 or all")
    parser.add_argument("--period-mib",type=int,default=8)
    parser.add_argument("--width-mib",type=int,default=1)
    parser.add_argument("--row-traces",type=Path,help="Build a selected-row replica from MAGI2_T8_TRACE_ROWS")
    parser.add_argument("--rows",type=int,default=256,help="Maximum selected rows per expert layer")
    parser.add_argument("--row-block",type=int,choices=(1,2,4,8,16,32,64),default=1,
                        help="Group adjacent replica candidates within each head")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    from backend.weights import inspect_checkpoint
    from tools.pack_experts import layer_list
    sources = inspect_checkpoint(args.model)
    chosen = [(i,sources[i+1]) for i in layer_list(args.layers)]
    if args.verify and args.dry_run:
        parser.error("Choose --dry-run or --verify")
    period, width = args.period_mib*MIB, args.width_mib*MIB
    from backend import t8_row_lane as hot
    selection = {}
    if args.row_block!=1 and not args.row_traces:
        parser.error("--row-block requires --row-traces")
    if args.row_traces and not args.verify:
        selection = {i:hot.frequent(args.row_traces,p,args.rows,block=args.row_block) for i,p in chosen}
        total = sum(b-a for i,p in chosen for a,b in hot.plan(p,selection[i],p.stat()))
    else:
        total = sum(stripe.capacity(p.stat().st_size,period,width) for _,p in chosen)
    if args.dry_run:
        print(f"{len(chosen)} layers need {total:,} bytes on another physical SSD")
        return
    if not args.verify:
        args.output.mkdir(parents=True,exist_ok=True)
        if total + 4*1024**3 > shutil.disk_usage(args.output).free:
            raise OSError("Insufficient total space for the selected layers and 4 GiB reserve")
    for i,source in chosen:
        if args.verify:
            size = verify(source,args.output,rows=hot.paths(args.output,source)[1].is_file())
        else:
            size = build(source,args.output,period,width,rows=selection.get(i))
        print(f"Layer {i} verified, {size:,} bytes",flush=True)


if __name__=="__main__":
    main()
