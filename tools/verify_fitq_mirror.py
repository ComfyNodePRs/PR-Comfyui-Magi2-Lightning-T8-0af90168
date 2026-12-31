"""Compare two complete copies of FITQ and save the read-only expert index."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend import t8_mirror
from backend.t8_stripe import identity


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(primary, replica, expected):
    a = primary.resolve(strict=True)
    b = replica.resolve(strict=True)
    if not a.is_dir() or not b.is_dir() or a.stat().st_dev == b.stat().st_dev:
        raise ValueError("Choose the 2.25bpw folders on two different volumes")
    data = dict(version=t8_mirror.VERSION, primary=str(a), replica=str(b), files={})
    for i, (name, (size, digest)) in enumerate(sorted(expected.items()), 1):
        ids = [identity(root / name) for root in (a,b)]
        if ids[0][0] == ids[1][0] or any(s[2] != size for s in ids):
            raise ValueError(f"Incorrect size or same volume: {name}")
        for root, before in zip((a,b), ids):
            p = root / name
            if p.resolve() != p or sha256(p) != digest or identity(p) != before:
                raise ValueError(f"Unexpected hash, link, or changed file: {p}")
        data["files"][name] = dict(primary=ids[0], replica=ids[1], digest=digest)
        print(f"Verified {i}/{len(expected)}: {name}", flush=True)
    t8_mirror.parse(data,expected)
    return data


def save(output, data):
    with output.open("x",encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", required=True, type=Path, help="Primary 2.25bpw directory")
    p.add_argument("--replica", required=True, type=Path, help="Identical 2.25bpw directory on a second SSD")
    p.add_argument("--output", required=True, type=Path, help="New JSON index, outside the model folders")
    args = p.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if (output.suffix.lower() != ".json" or not output.parent.is_dir() or any(
            output.is_relative_to(d.resolve()) for d in (args.primary,args.replica))):
        p.error("Choose a new .json file outside both model directories")
    data = compare(args.primary, args.replica, t8_mirror.specs())
    save(output, data)
    print("Verified FITQ mirror index:", output)


if __name__ == "__main__":
    main()
