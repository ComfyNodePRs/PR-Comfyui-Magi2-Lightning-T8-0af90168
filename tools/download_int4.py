"""Resumable downloader for the pinned MAGI-2 INT4 + R2V installation."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import quote

import requests
from filelock import FileLock

if __package__:
    from .verify_models import DEFAULT_ROOT, load_manifest, verify_models, _save_report
else:
    # Portable and isolated Python builds can omit the script directory.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verify_models import DEFAULT_ROOT, load_manifest, verify_models, _save_report

BLOCK = 32 * 1024**2
_local = threading.local()


def _client():
    if not hasattr(_local, "client"):
        _local.client = requests.Session()
        _local.client.headers["Accept-Encoding"] = "identity"
    return _local.client


def transfer(root, entry, pool, attempts):
    target = root / entry["path"]
    name = entry["path"]
    size = entry["size"]
    if not target.resolve().is_relative_to(root):
        raise ValueError("Unsafe model path")
    if target.exists():
        if target.stat().st_size == size:
            return
        raise FileExistsError(f"Check the existing file before resuming: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    key = entry["sha256"] or entry["git_blob"]
    work = root / ".t8-download"
    partial = work / (key + ".partial")
    state = work / (key + ".json")
    done = set()
    if partial.exists() and state.exists() and partial.stat().st_size == size:
        done.update(json.loads(state.read_text()))
    else:
        with partial.open("wb") as f:
            f.truncate(size)
    guard = threading.Lock()
    url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**entry) + quote(entry["source"])
    signed = None
    total = (size + BLOCK - 1) // BLOCK
    start_time, initial = time.monotonic(), len(done)
    print(f"start {name} {len(done)}/{total}", flush=True)

    def fetch(i):
        nonlocal signed
        lo, hi = i * BLOCK, min(size, (i + 1) * BLOCK)
        pos = lo
        for attempt in range(attempts):
            address = None
            try:
                with guard:
                    if signed is None:
                        with _client().get(url, allow_redirects=False, stream=True, timeout=(20, 60)) as r:
                            r.raise_for_status()
                            signed = requests.compat.urljoin(url, r.headers.get("location", url))
                    address = signed
                headers = {"Range": f"bytes={pos}-{hi-1}"} if size > BLOCK else {}
                with _client().get(address, headers=headers, stream=True, timeout=(15, 30)) as r:
                    r.raise_for_status()
                    if headers and (r.status_code != 206 or
                            r.headers.get("Content-Range") != f"bytes {pos}-{hi-1}/{size}"):
                        raise IOError("Range mismatch")
                    with partial.open("r+b", buffering=0) as f:
                        f.seek(pos)
                        for blob in r.iter_content(512 * 1024):
                            if pos + len(blob) > hi or f.write(blob) != len(blob):
                                raise IOError("Invalid range length or short write")
                            pos += len(blob)
                        if pos != hi:
                            raise IOError("Truncated download")
                break
            except (OSError, requests.RequestException) as error:
                if size <= BLOCK or pos >= hi:
                    pos = lo
                with guard:
                    if signed == address:
                        signed = None
                print(f"retry {name} block {i}, attempt {attempt + 1}: {type(error).__name__}", flush=True)
                if attempt + 1 >= attempts:
                    raise RuntimeError(f"Failed {name}, block {i}") from None
                time.sleep(min(60, 2**min(attempt, 6)))
        with guard:
            done.add(i)
            _save_report(state, json.dumps(sorted(done)))
            elapsed = max(time.monotonic() - start_time, 1e-6)
            rate = min(size, (len(done) - initial) * BLOCK) / elapsed / 1e6
            print(f"{name} {len(done)}/{total} blocks (~{rate:.1f} MB/s)", flush=True)

    list(pool.map(fetch, [i for i in range(total) if i not in done]))
    check = dict(entry, path=partial.relative_to(root).as_posix())
    if not verify_models(root, [check], check_hash=True)["ok"]:
        state.unlink(missing_ok=True)
        raise IOError(f"Digest mismatch, rerun to download again: {name}")
    if target.exists():
        raise FileExistsError(target)
    for retry in range(10):
        try:
            partial.rename(target)
            break
        except PermissionError:
            if retry == 9:
                raise
            time.sleep(.5)
    state.unlink(missing_ok=True)
    print("verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 25))
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--components-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.models_dir.resolve()
    entries = [item for item in load_manifest()
               if not (args.components_only and item["path"].startswith("MAGI-2-"))]
    if args.attempts < 1:
        parser.error("attempts must be positive")
    report = verify_models(root, entries)
    print(f"{report['completed_files']}/{len(entries)} files, "
          f"{report['completed_bytes']/1e9:.3f}/{report['total_bytes']/1e9:.3f} GB in {root}", flush=True)
    if args.dry_run:
        return
    work = root / ".t8-download"
    work.mkdir(parents=True, exist_ok=True)
    if not work.resolve().is_relative_to(root):
        raise ValueError("Unsafe download directory")
    with FileLock(str(work / "download.lock"), timeout=0):
        if report["total_bytes"] - report["completed_bytes"] > shutil.disk_usage(root).free + sum(
                p.stat().st_size for p in work.glob("*.partial")):
            raise IOError("Insufficient disk space")
        with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for entry in sorted(entries, key=lambda e: (e["size"] >= 30_000_000,
                                                        e["path"].startswith("MAGI-2-"), e["size"])):
                transfer(root, entry, pool, args.attempts)
        result = verify_models(root, entries, check_hash=True)
        _save_report(work / ("components.json" if args.components_only else "verified.json"),
                     json.dumps(result, indent=2, ensure_ascii=False))
        if not result["ok"]:
            raise IOError(f"Check model hashes in {work}")
        print("All selected files verified.", flush=True)


if __name__ == "__main__":
    main()
