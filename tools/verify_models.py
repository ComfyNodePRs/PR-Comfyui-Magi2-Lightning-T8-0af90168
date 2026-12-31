"""Check local MAGI-2 INT4 + R2V files against the pinned manifest, offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time


DEFAULT_MANIFEST = Path(__file__).resolve().with_name("int4_r2v.json")
DEFAULT_ROOT = DEFAULT_MANIFEST.parents[1] / "models" / "magi2"
_SHARD = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
_DEVICE = re.compile(r"CON|NUL|PRN|AUX|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.I)


def _safe_relative_path(name):
    # Use the same restrictions when checking a Windows package from Linux.
    if not isinstance(name, str) or re.search(r'[\\:<>"|?*\x00-\x1f]', name):
        return False
    for part in name.split("/"):
        if (not part or part.endswith((" ", "."))
                or _DEVICE.fullmatch(part.split(".")[0].rstrip())):
            return False
    return True


def load_manifest(manifest=DEFAULT_MANIFEST):
    """Validate the complete list before reading any model files."""
    entries = (manifest if isinstance(manifest, list)
               else json.loads(Path(manifest).read_text(encoding="utf-8-sig")))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty model manifest list")
    seen = set()
    for item in entries:
        if not isinstance(item, dict) or not _safe_relative_path(item.get("path")):
            raise ValueError("Unsafe or missing model path in manifest")
        name = item["path"]
        if name.casefold() in seen:
            raise ValueError(f"Duplicate model path: {name}")
        seen.add(name.casefold())
        if type(item.get("size")) is not int or item["size"] < 0:
            raise ValueError(f"Invalid file size: {name}")
        field, length = ("sha256", 64) if item.get("sha256") is not None else ("git_blob", 40)
        checksum = item.get(field)
        if (not isinstance(checksum, str) or len(checksum) != length
                or not re.fullmatch("[a-fA-F0-9]+", checksum)):
            raise ValueError(f"Invalid {field} checksum: {name}")
    return entries


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _digest(path, info, lfs):
    if lfs:
        digest = hashlib.sha256()
    else:
        # Git blob IDs include the object header. For LFS files the Git ID
        # refers to a pointer, so only their payload SHA-256 is meaningful.
        digest = hashlib.sha1(f"blob {info.st_size}\0".encode("ascii"), usedforsecurity=False)
    remaining = info.st_size
    view = memoryview(bytearray(min(8 * 1024**2, remaining)))
    with path.open("rb", buffering=0) as file:
        if _identity(os.fstat(file.fileno())) != _identity(info):
            return None
        while remaining:
            count = file.readinto(view[:remaining])
            if not count:
                return None
            digest.update(view[:count])
            remaining -= count
        if _identity(os.fstat(file.fileno())) != _identity(info):
            return None
    return digest.hexdigest() if _identity(path.stat()) == _identity(info) else None


def _check_one(root, item, check_hash):
    target = (root / item["path"]).resolve()
    if not target.is_relative_to(root):
        return {"reason": "path_escape"}
    info = target.stat()
    if not stat.S_ISREG(info.st_mode):
        return {"reason": "not_regular"}
    if info.st_size != item["size"]:
        return {"reason": "size_mismatch", "expected": item["size"], "actual": info.st_size}
    if check_hash:
        lfs = item.get("sha256") is not None
        field = "sha256" if lfs else "git_blob"
        actual = _digest(target, info, lfs)
        if actual is None:
            return {"reason": "file_changed"}
        if actual != item[field].lower():
            return {"reason": "hash_mismatch", "algorithm": field,
                    "expected": item[field], "actual": actual}
    return None


def verify_models(root=DEFAULT_ROOT, manifest=DEFAULT_MANIFEST, *, check_hash=False):
    """Count completed manifest entries only. Ignore Hugging Face staging files."""
    root = Path(root).resolve()
    entries = load_manifest(manifest)
    missing, invalid = [], []
    completed_bytes = completed_files = completed_shards = total_shards = 0
    for item in entries:
        name = item["path"]
        shard = bool(_SHARD.fullmatch(Path(name).name))
        total_shards += int(shard)
        try:
            problem = _check_one(root, item, check_hash)
        except FileNotFoundError:
            missing.append(name)
            continue
        except (OSError, RuntimeError) as error:
            problem = {"reason": "unreadable", "detail": str(error)}
        if problem:
            invalid.append({"path": name, **problem})
            continue
        completed_files += 1
        completed_bytes += item["size"]
        completed_shards += int(shard)
    return {
        "ok": not missing and not invalid, "mode": "hash" if check_hash else "size",
        "root": str(root),
        "completed_files": completed_files, "total_files": len(entries),
        "completed_bytes": completed_bytes, "total_bytes": sum(item["size"] for item in entries),
        "completed_shards": completed_shards, "total_shards": total_shards,
        "missing": missing, "invalid": invalid,
    }


def _save_report(output, payload):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with tmp:
            tmp.write(payload.encode("utf-8"))
        # Windows indexers can hold the previous progress file briefly.
        for retry in range(10):
            try:
                os.replace(tmp.name, output)
                break
            except PermissionError:
                if retry == 9:
                    raise
                time.sleep(min(.5, .02 * 2**retry))
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--hash", action="store_true",
                        help="Read all complete files and verify LFS SHA-256 or Git blob IDs")
    parser.add_argument("--json", metavar="PATH", nargs="?", const="-",
                        help="Write a JSON report to PATH, or use '-' for stdout")
    args = parser.parse_args(argv)
    try:
        entries = load_manifest(args.manifest)
        if args.json and args.json != "-":
            output = Path(args.json).absolute()
            target = output.resolve()
            if (target == args.manifest.resolve()
                    or any(target == (args.models_dir / e["path"]).resolve() for e in entries)):
                parser.error("The JSON report would overwrite the manifest or a model file")
        report = verify_models(args.models_dir, entries, check_hash=args.hash)
        if args.json:
            payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            if args.json == "-":
                print(payload, end="")
                return int(not report["ok"])
            _save_report(output, payload)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print("{mode}: files {completed_files}/{total_files}, MAGI-2 shards "
          "{completed_shards}/{total_shards}, bytes {completed_bytes}/{total_bytes}".format(**report))
    for name in report["missing"]:
        print(f"missing: {name}")
    for issue in report["invalid"]:
        print(f"{issue['reason']}: {issue['path']}")
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
