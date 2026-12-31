"""Download or verify pinned MAGI-2 FITQ 1.35 / 2.25 bpw shards and shared audio stats."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

if __package__:
    from .progress import FITQ_MANIFEST, fitq_progress
    from .verify_models import DEFAULT_ROOT, load_manifest, verify_models, _save_report
else:
    # Portable and isolated Python builds can omit the script directory.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from progress import FITQ_MANIFEST, fitq_progress
    from verify_models import DEFAULT_ROOT, load_manifest, verify_models, _save_report

REPO="IHaBiS/MAGI-2-FITQ"
REVISION="0bf74d9f202de1e85c09ca74433ab25eeb98cfc3"
REVISION_135="fa76a47b76787df08007a27dd46b4c486b8e0b63"
AUDIO="audio_latent_stats.safetensors"


def entries(bpw="2.25"):
    if bpw=="1.35":
        rows=load_manifest(FITQ_MANIFEST.with_name("fitq_135.json"))
        names=["1.35bpw/config.json","1.35bpw/magi2_fitq_manifest.json","1.35bpw/core.safetensors"]
        names+=[f"1.35bpw/moe_layer_{i:02d}.safetensors" for i in range(2,38)]
        if ([r["path"] for r in rows]!=names or any(r["source"]!=r["path"] or r["repo"]!=REPO
                or r["revision"]!=REVISION_135 for r in rows) or sum(r["size"] for r in rows)!=99167968022
                or not all(r["sha256"] for r in rows[2:])):
            raise ValueError("Invalid pinned 1.35 bpw manifest")
        return rows
    if bpw!="2.25":
        raise ValueError("Expected --bpw 1.35 or 2.25")
    rows=load_manifest(FITQ_MANIFEST)
    names=["2.25bpw/config.json","2.25bpw/magi2_fitq_manifest.json","LICENSE","NOTICE","README.md",
           "2.25bpw/core.safetensors"]+[f"2.25bpw/moe_layer_{i:02d}.safetensors" for i in range(2,38)]
    if ([r["path"] for r in rows]!=names or any(r["source"]!=r["path"] or r["repo"]!=REPO
            or r["revision"]!=REVISION for r in rows) or sum(r["size"] for r in rows)!=152262126926):
        raise ValueError("Invalid pinned 2.25 bpw manifest")
    return rows


def _bpw(rows):
    return "1.35" if rows[0]["path"].startswith("1.35bpw/") else "2.25"


def stats_entry(base,bpw="2.25"):
    if bpw not in ("1.35","2.25"):
        raise ValueError("Unknown FITQ precision")
    row,=(x for x in load_manifest() if x["path"]=="MAGI-2-INT4-ConvRot/"+AUDIO)
    if not (base/"MAGI-2-FITQ"/(bpw+"bpw")/AUDIO).is_file() and (base/row["path"]).is_file():
        return base,row
    return base/"MAGI-2-FITQ",dict(row,path=bpw+"bpw/"+AUDIO)


def check(base,rows):
    root=base/"MAGI-2-FITQ"
    report=verify_models(root,rows,check_hash=True)
    missing=set(report["missing"])|{x["path"] for x in report["invalid"]}
    moe=sum("moe_layer_" in r["path"] and r["path"] not in missing for r in rows)
    bpw=_bpw(rows)
    folder,stat=stats_entry(base,bpw)
    report.update(revision=REVISION_135 if bpw=="1.35" else REVISION,bpw=bpw,moe_files=moe,
                  audio_stats=verify_models(folder,[stat],check_hash=True),
                  finished=datetime.now(timezone.utc).isoformat())
    report["ok"]=report["ok"] and report["audio_stats"]["ok"]
    return report


def download(base,rows,workers,attempts):
    from filelock import FileLock
    if __package__:
        from .download_int4 import transfer
    else:
        from download_int4 import transfer
    folder=base/"MAGI-2-FITQ"
    folder.mkdir(parents=True,exist_ok=True)
    root=folder.resolve()
    work=root/".t8-download"
    work.mkdir(exist_ok=True)
    if not work.resolve().is_relative_to(root):
        raise ValueError("Unsafe FITQ staging directory")
    with FileLock(str(work/"fitq.lock"),timeout=0):
        status=verify_models(root,rows)
        if status["invalid"]:
            raise FileExistsError(f"Check existing FITQ files before resuming: {status['invalid']}")
        bpw=_bpw(rows)
        aux,stats=stats_entry(base,bpw)
        todo=rows+([stats] if aux==folder else [])
        for entry in todo:
            key=entry["sha256"] or entry["git_blob"]
            for suffix in (".partial",".json"):
                temp=work/(key+suffix)
                if temp.is_symlink() or not temp.resolve().is_relative_to(work.resolve()):
                    raise ValueError("Unsafe FITQ staging file")
        # The range downloader pre-allocates the current partial file.
        # Count only matching regular files once when resuming a large core.
        allocated=0
        for item in rows:
            temp=work/((item["sha256"] or item["git_blob"])+".partial")
            if item["path"] in status["missing"] and temp.is_file() and temp.stat().st_size==item["size"]:
                allocated+=temp.stat().st_size
        if status["total_bytes"]-status["completed_bytes"]>shutil.disk_usage(root).free+allocated:
            raise IOError("Insufficient disk space for remaining FITQ shards")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in todo:
                transfer(root,row,pool,attempts)
        result=check(base,rows)
        report="verified-135.json" if bpw=="1.35" else "verified.json"
        _save_report(work/report,json.dumps(result,ensure_ascii=False,indent=2))
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir",type=Path,default=DEFAULT_ROOT,help="The magi2 model directory")
    parser.add_argument("--bpw",choices=("1.35","2.25"),default="2.25",help="Layer-sharded FITQ variant")
    parser.add_argument("--workers",type=int,choices=range(1,25),default=8)
    parser.add_argument("--attempts",type=int,default=20)
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run",action="store_true",help="Check local sizes and block state only")
    action.add_argument("--verify-only",action="store_true",help="Read all hashes locally without downloading")
    args=parser.parse_args(argv)
    if args.attempts<1:parser.error("attempts must be positive")
    base=args.models_dir.resolve()
    rows=entries(args.bpw)
    print(fitq_progress(base/"MAGI-2-FITQ",rows)["description"],flush=True)
    if args.dry_run:return
    if args.verify_only:
        result=check(base,rows)
    else:
        from filelock import Timeout
        try:
            result=download(base,rows,args.workers,args.attempts)
        except Timeout:
            raise SystemExit("A FITQ download is active. Use --dry-run to check progress.") from None
    if not result["ok"]:
        print(json.dumps(result,indent=2,ensure_ascii=False))
        raise SystemExit("FITQ verification failed")
    print("Verified core, 36 MoE shards, metadata and audio statistics.",flush=True)


if __name__=="__main__":main()
