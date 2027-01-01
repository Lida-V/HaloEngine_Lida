# Copyright (c) 2026 Lida
"""OS05 試作の実行ファイルを Windows から2つのOS向けに作る（Zig 0.14.1）。python engine/gpu_trial/build.py [sdl|wgpu ...]"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/OS05"
ZIG = ROOT / "work/EI15/tools/ziglang/zig.exe"


def one(api, system):
    win = system == "windows"
    out = WORK / "bin" / system
    out.mkdir(parents=True, exist_ok=True)
    exe = out / (f"trial_{api}" + (".exe" if win else ""))
    if api == "sdl":
        inc = [ROOT / "work/OS04/source/SDL3-3.4.22/include"]
        lib = ROOT / ("bin/sdl/win32-amd64/SDL3.dll" if win else "bin/sdl/linux-amd64/libSDL3.so.0")
    else:
        d = WORK / f"wgpu-{system}-x86_64{'-msvc' if win else ''}-release"
        inc = [d / "include"]
        lib = d / "lib" / ("wgpu_native.dll" if win else "libwgpu_native.so")
    shutil.copy2(lib, out)
    with tempfile.TemporaryDirectory() as t:      # リンカは日本語のパスを渡さない
        shutil.copy2(lib, Path(t) / lib.name)
        r = subprocess.run([str(ZIG), "c++", "-O2", "-std=c++17", "-target", "x86_64-windows-gnu" if win else "x86_64-linux-gnu.2.28", *(f"-I{i}" for i in inc), str(ROOT / f"engine/gpu_trial/trial_{api}.cpp"),
                            str(Path(t) / lib.name), "-o", str(Path(t) / exe.name), *([] if win else ["-Wl,-rpath,$ORIGIN"])], capture_output=True, text=True, encoding="utf8", errors="replace", cwd=t)
        if r.returncode:
            raise SystemExit(f"{api} {system}\n{r.stderr[:3500]}")
        b = (Path(t) / exe.name).read_bytes()
        if api == "wgpu" and not win:      # SONAME の無い .so は、作った場所のパスで記録される。名前だけに直す
            old = str(Path(t) / lib.name).encode() + b"\0"
            assert b.count(old) == 1
            b = b.replace(old, (lib.name.encode() + b"\0").ljust(len(old), b"\0"))
        exe.write_bytes(b)
    print(exe.relative_to(ROOT), exe.stat().st_size)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as p:
        list(p.map(lambda j: one(*j), [(a, s) for a in sys.argv[1:] or ("sdl", "wgpu") for s in ("windows", "linux")]))
