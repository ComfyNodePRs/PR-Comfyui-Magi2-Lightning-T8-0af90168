"""Run the pinned downloader until verified, retrying hung connections."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock

if __package__:
    from .verify_models import DEFAULT_ROOT, verify_models
else:
    from verify_models import DEFAULT_ROOT, verify_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 25))
    args = parser.parse_args()
    root = args.models_dir.resolve()
    state = root / ".t8-download"
    state.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(Path(__file__).with_name("download_int4.py")),
               "--workers", str(args.workers), "--models-dir", str(root)]
    with FileLock(str(state / "supervisor.lock"), timeout=0):
        fails = 0
        while fails < 12:
            before = verify_models(root)
            if before["invalid"]:
                raise SystemExit(f"Inspect existing files before retrying: {before['invalid']}")
            with (state / "transfer.log").open("ab", buffering=0) as log:
                print(time.strftime("%Y-%m-%d %H:%M:%S"), "Starting transfer", flush=True)
                proc = subprocess.Popen(command, stdout=log, stderr=log,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    last_write = time.monotonic()
                    length = os.fstat(log.fileno()).st_size
                    while proc.poll() is None:
                        try:
                            proc.wait(10)
                            break
                        except subprocess.TimeoutExpired:
                            pass
                        current = os.fstat(log.fileno()).st_size
                        if current != length:
                            last_write, length = time.monotonic(), current
                        # File verification may take many minutes on large SSDs.
                        if time.monotonic() - last_write > 120:
                            if verify_models(root)["ok"]:
                                last_write = time.monotonic()
                                continue
                            print("No progress for two minutes, resuming saved blocks", flush=True)
                            proc.terminate()
                            proc.wait()
                            break
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
            if proc.returncode == 0:
                print("Finished and verified", flush=True)
                return
            after = verify_models(root)
            if after["ok"]:
                raise SystemExit("Verification failed. Review transfer.log and verified.json.")
            fails = 0 if after["completed_files"] > before["completed_files"] else fails + 1
            time.sleep(min(300, 5 * 2**min(6, fails)))
        raise SystemExit("Repeated transfer failure. Inspect .t8-download/transfer.log")


if __name__ == "__main__":
    main()
