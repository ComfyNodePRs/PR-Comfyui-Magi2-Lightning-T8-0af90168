"""Download the optional community MAGI-2 DMD2 v3 WIP adapter into models/loras."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

if __package__:
    from .download_int4 import transfer
else:
    from download_int4 import transfer

NAME = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
ENTRY = dict(path=NAME, repo="Alissonerdx/MAGI-2-ComfyUI", source="loras/" + NAME,
             revision="94bc118df750c7fa1dd62ad3c8f9d1aad10abf9f", size=184062856,
             sha256="74458244d1ef03e08453a5a26ceae137680c7c410ec4fb2eded40d55d7672da6")


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    base = root.parents[1] if root.parent.name == "custom_nodes" else root
    p.add_argument("--loras-dir", type=Path, default=base / "models/loras")
    folder = p.parse_args().loras_dir.resolve()
    work = folder / ".t8-download"
    if not work.resolve().is_relative_to(folder):
        raise ValueError("Unsafe download folder")
    work.mkdir(exist_ok=True, parents=True)
    with FileLock(str(work / "dmd2.lock"), timeout=0), ThreadPoolExecutor(max_workers=6) as workers:
        transfer(folder, ENTRY, workers, 8)
        result = folder / NAME
        digest = sha256()
        with result.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024**2), b""):
                digest.update(chunk)
        if digest.hexdigest() != ENTRY["sha256"]:
            raise IOError(f"Invalid SHA256 for {result}")
        print(result, digest.hexdigest())


if __name__ == "__main__":
    main()
