"""Opt-in build of the AVX2 CPU extension. Uses only installed system tools."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile

NATIVE = Path(__file__).resolve().parents[1] / "native"


def windows_flags(compiler):
    if os.getenv("INCLUDE") and os.getenv("LIB"):
        return [], []
    toolchain = Path(compiler).resolve().parents[3]
    sdk = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Windows Kits/10"
    versions = [p.name for p in (sdk / "Include").glob("10.*") if (sdk / "Lib" / p.name).is_dir()]
    if not versions:
        raise SystemExit("Windows SDK not found. Use an x64 Native Tools Command Prompt.")
    version = max(versions, key=lambda s: tuple(map(int, s.split("."))))
    inc = [toolchain / "include"] + [sdk / "Include" / version / x for x in ("ucrt", "shared", "um")]
    lib = [toolchain / "lib/x64"] + [sdk / "Lib" / version / x / "x64" for x in ("ucrt", "um")]
    return ["/I" + str(p) for p in inc], ["/LIBPATH:" + str(p) for p in lib]


def main():
    if platform.machine().lower() not in ("x86_64", "amd64") or sys.platform not in ("win32", "linux"):
        raise SystemExit("This optional build targets x86-64 Windows and Linux only.")
    sources = [str(NATIVE / src) for src in ("convrot.cpp", "gguf.cpp")]
    if sys.platform == "win32":
        compiler = shutil.which("cl")
        if not compiler:
            raise SystemExit("MSVC missing. Run in an x64 Native Tools Command Prompt.")
        flags, libs = windows_flags(compiler)
        name = "magi2_t8.dll"
        cmd = [compiler, "/nologo", "/O2", "/EHsc", "/std:c++17", "/arch:AVX2", "/fp:precise",
               "/openmp", "/MD", "/LD", *flags, *sources, "/link", "/OUT:" + name, *libs]
    else:
        name = "libmagi2_t8.so"
        cmd = [os.getenv("CXX", "g++"), "-std=c++17", "-mavx2", "-mf16c", "-O3",
               "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC", *sources, "-o", name]
    with tempfile.TemporaryDirectory(dir=NATIVE) as tmp:
        subprocess.run(cmd, cwd=tmp, check=True)
        os.replace(Path(tmp) / name, NATIVE / name)
    print("Built", NATIVE / name)


if __name__ == "__main__":
    main()
