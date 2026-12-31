"""Live local file and block progress. No model loading, GPU or network access."""
import argparse
import json
from pathlib import Path
import time

if __package__:
    from .verify_models import DEFAULT_ROOT, load_manifest, verify_models
else:
    from verify_models import DEFAULT_ROOT, load_manifest, verify_models


def _partial_bytes(root,entries,missing):
    partial = 0
    blocks = 32 * 1024**2
    active = []
    for entry in entries:
        if entry["path"] not in missing:
            continue
        stem = entry["sha256"] or entry["git_blob"]
        work = root / ".t8-download"
        try:
            if (work / f"{stem}.partial").stat().st_size != entry["size"]:
                continue
            state = work / f"{stem}.json"
            if state.stat().st_size > 4 * 1024**2:
                continue
            items = json.loads(state.read_text())
            if not isinstance(items,list):
                continue
            done = {i for i in items if type(i) is int}
            covered = sum(min(blocks, entry["size"] - i * blocks) for i in done
                          if type(i) is int and 0 <= i * blocks < entry["size"])
        except (OSError, ValueError, TypeError):
            continue
        active.append(f"{entry['path']}  {covered/1e9:.3f}/{entry['size']/1e9:.3f} GB")
        partial += covered
    return partial, active


FITQ_MANIFEST = Path(__file__).resolve().with_name("fitq_225.json")
FITQ_135_MANIFEST = FITQ_MANIFEST.with_name("fitq_135.json")


def fitq_progress(folder, manifest=FITQ_MANIFEST):
    """Offline status for either sharded FITQ variant. Ignore preallocated empty blocks."""
    folder=Path(folder).resolve()
    entries=load_manifest(manifest)
    report=verify_models(folder,entries)
    pending=set(report["missing"]) | {x["path"] for x in report["invalid"]}
    extra,active=_partial_bytes(folder,entries,set(report["missing"]))
    received=report["completed_bytes"]+extra
    total=report["total_bytes"]
    banks=[e["path"] for e in entries if Path(e["path"]).name.startswith("moe_layer_")]
    present=len(set(banks)-pending)
    bpw = "1.35" if any(e["path"].startswith("1.35bpw/") for e in entries) else "2.25"
    core="待完成" if bpw+"bpw/core.safetensors" in pending else "大小匹配"
    pct=100*received/max(1,total)
    lines=[f"FITQ {bpw} bpw    {pct:.2f}%    {received/1e9:.3f}/{total/1e9:.3f} GB",
           f"核心文件{core}    专家分片 {present}/{len(banks)}", *active]
    lines.extend(f"异常  {e['path']}  {e['reason']}" for e in report["invalid"])
    lines.append(f"当前进度按文件大小和已记录分块统计。完整性检查可用 download_fitq.py --bpw {bpw} --verify-only。")
    report.update(received_bytes=received,moe_files=present,description="\n".join(lines))
    return report


def progress(root):
    root = Path(root).resolve()
    entries = load_manifest()
    report = verify_models(root, entries)
    missing = set(report["missing"])
    partial,active=_partial_bytes(root,entries,missing)
    installed, total = report["completed_bytes"], report["total_bytes"]
    lines = [f"INT4 + R2V    {100*(installed+partial)/total:.2f}%    {(installed+partial)/1e9:.3f}/{total/1e9:.3f} GB",
             f"文件大小符合清单 {report['completed_files']}/{report['total_files']}    "
             f"主模型分片 {report['completed_shards']}/{report['total_shards']}",
             f"完整文件 {installed/1e9:.3f} GB    临时分块 {partial/1e9:.3f} GB"]
    lines.extend(active)
    lines.extend(f"异常  {e['path']}  {e['reason']}" for e in report["invalid"])
    if missing:
        lines.append("尚缺  " + "、".join(report["missing"][:3]) + (" 等" if len(missing)>3 else ""))
    lines.append("进度只核对文件大小。完整性请使用 verify_models.py --hash 校验。")
    report.update(received_bytes=installed+partial, description="\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--watch", type=float, default=0, help="Refresh interval in seconds")
    args = parser.parse_args()
    start, initial = time.monotonic(), None
    while True:
        report = progress(args.models_dir)
        print(report["description"], flush=True)
        if initial is None:
            initial = report["received_bytes"]
        elif report["received_bytes"] > initial:
            speed = (report["received_bytes"]-initial) / (time.monotonic()-start)
            hours = (report["total_bytes"]-report["received_bytes"]) / speed / 3600
            print(f"本次观察平均 {speed/1e6:.2f} MB/s，按此速度剩余约 {hours:.1f} 小时。", flush=True)
        if report["ok"] or args.watch <= 0:
            break
        time.sleep(max(1, args.watch))


if __name__ == "__main__":
    main()
