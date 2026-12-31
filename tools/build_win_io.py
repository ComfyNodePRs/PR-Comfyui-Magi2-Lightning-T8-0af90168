"""Optional x64 Windows I/O worker. Build with the installed MSVC and SDK only."""
from pathlib import Path
import os
import sys
import platform
import shutil
import subprocess
import tempfile

if __package__:
    from .build_native import windows_flags, NATIVE
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_native import windows_flags, NATIVE

def main():
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("The I/O worker is for 64-bit Windows.")
    compiler = shutil.which("cl.exe")
    if not compiler:
        raise SystemExit("MSVC missing. Use the x64 Native Tools Command Prompt.")
    inc, lib = windows_flags(compiler)
    name = "magi2_t8_win_io.dll"
    cmd = [compiler, "/nologo", "/O2", "/EHsc", "/std:c++17", "/W4", "/MT", "/LD", *inc,
           str(NATIVE / "win_io.cpp"), "/link", "kernel32.lib", "/OUT:" + name, *lib]
    with tempfile.TemporaryDirectory(dir=NATIVE) as tmp:
        subprocess.run(cmd,cwd=tmp,check=True)
        os.replace(Path(tmp)/name,NATIVE/name)
    print("Built",NATIVE/name)

if __name__ == "__main__":
    main()
