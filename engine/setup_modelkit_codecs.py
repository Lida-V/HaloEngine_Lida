# Copyright (c) 2026 Lida
"""MC36 任意の圧縮GLB支援。--fetch 指定時だけ公式配布物を作業用フォルダへ取得。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"work/MC36/codecs"
SRC = BASE/"src"
UNITS = ["indexcodec.cpp", "vertexcodec.cpp", "vertexfilter.cpp"]
EXPORT = ["decodeVertexBuffer", "decodeIndexBuffer", "decodeIndexSequence",
          "decodeFilterOct", "decodeFilterQuat", "decodeFilterExp", "decodeFilterColor",
          "encodeFilterOct", "encodeFilterQuat", "encodeFilterExp", "encodeFilterColor",
          "encodeVertexBuffer", "encodeVertexBufferBound", "encodeVertexVersion",
          "encodeIndexBuffer", "encodeIndexBufferBound", "encodeIndexSequence", "encodeIndexSequenceBound"]


def fetch(out, tag, abi):
    def get(url):
        with urlopen(url, timeout=60) as stream:
            return stream.read()
    SRC.mkdir(exist_ok=True, parents=True)
    for name in [*UNITS, "meshoptimizer.h", "LICENSE.md"]:
        if not (SRC/name).exists():
            path = name if name == "LICENSE.md" else "src/"+name
            data = get("https://raw.githubusercontent.com/zeux/meshoptimizer/v1.3/"+path)
            (SRC/name).write_bytes(data)
    files = json.loads(get("https://pypi.org/pypi/DracoPy/2.2.0/json"))["urls"]
    match = [f for f in files if f"-{abi}-{abi}-" in f["filename"] and tag in f["filename"]
             and ("macosx" in f["filename"] or not tag.endswith(".whl"))]
    if len(match) != 1:
        raise SystemExit(f"DracoPy 2.2.0 の配布物を確認してください {abi} {tag}")
    meta, = match
    data = get(meta["url"])
    if hashlib.sha256(data).hexdigest() != meta["digests"]["sha256"]:
        raise SystemExit("DracoPy のダウンロードが不完全です")
    with ZipFile(io.BytesIO(data)) as wheel:
        for f in wheel.namelist():
            if ".data/" not in f or ".data/platlib/" in f:
                wheel.extract(f, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--linux", action="store_true", help="WindowsのEI15のZigでUbuntu x64向けに作る")
    group.add_argument("--mac", choices=("arm64","x86_64"), help="macOS 11以降向けの仮ビルド")
    args = ap.parse_args()
    osname = "linux" if args.linux else "darwin" if args.mac else sys.platform
    cpu = "x86_64" if args.linux else args.mac or platform.machine().lower()
    cpu = {"amd64":"x86_64"}.get(cpu, cpu)
    abi = "cp312" if args.linux else "cp313" if args.mac else "cp%d%d" % sys.version_info[:2]
    tag = {"win32":"win_amd64", "linux":"manylinux_2_24_"+cpu, "darwin":cpu+".whl"}[osname]
    if osname == "win32" and cpu != "x86_64":
        raise SystemExit("Windowsのビルドはx64専用です")
    machine = "amd64" if osname == "win32" else cpu
    out = BASE/f"{osname}-{machine}-{abi}"
    out.mkdir(exist_ok=True, parents=True)
    if args.fetch:
        fetch(out, tag, abi)
    if osname == "win32":
        where = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
        vs = subprocess.check_output([where, "-latest", "-products", "*", "-requires",
                                      "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                      "-property", "installationPath"], text=True).strip()
        vc = Path(vs)/"VC/Auxiliary/Build/vcvars64.bat"
        command = ["/nologo","/O2","/MT","/EHsc","/std:c++17","/LD","/DNDEBUG",*UNITS,
                   "/link", "/OUT:"+str(out/"meshopt.dll"), "/IMPLIB:meshopt.lib",
                   *["/EXPORT:meshopt_"+n for n in EXPORT]]
        subprocess.run(f'call "{vc}" >nul && cl '+subprocess.list2cmdline(command), shell=True,
                       cwd=SRC, check=True)
    else:
        cc = [os.environ.get("CXX", "c++")]
        env = dict(os.environ)
        if args.linux or args.mac:
            target = "x86_64-linux-gnu.2.28" if args.linux else (
                "aarch64-macos.11.0" if args.mac == "arm64" else "x86_64-macos.11.0")
            cc = [ROOT/"work/EI15/tools/ziglang/zig.exe", "c++", "-target", target]
            env["ZIG_GLOBAL_CACHE_DIR"] = str(ROOT/"work/EI15/cache")
        lib = "meshopt.dylib" if osname == "darwin" else "meshopt.so"
        flags = ["-Wl,-install_name,@rpath/meshopt.dylib"] if osname=="darwin" else []
        subprocess.run([*cc, "-std=c++17", "-O2", "-g0", "-fPIC", "-shared", "-DNDEBUG", *flags,
                        *UNITS, "-o", out/lib], cwd=SRC, check=True, env=env)
    print(out)


if __name__ == "__main__":
    main()
