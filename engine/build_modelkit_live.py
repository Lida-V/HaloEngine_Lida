# Copyright (c) 2026 Lida
"""制作机のCPU再生器。Macは制作に使うPythonで python3 engine/build_modelkit_live.py。

MacではApple clangでこの端末用を作る。Apple Silicon で --release を付けると評価用ZIPに入れる版を作る。
Windowsでは既設のMSVCとZigで各OS用を作る。
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"work/MC36/codecs"
SOURCE = ROOT/"engine/modelkit_live.c"


def _mac(bundle=False):
    arch = platform.machine().lower()
    if bundle:
        # C の関数を ctypes で呼ぶので、配布版は Python の版に依存しない。
        sys.path.insert(0, str(ROOT))
        from halo import release
        lib = ROOT/release.MAC_LIVE
        source = release.modelkit_source(ROOT)
    else:
        tag = "darwin-%s-cp%d%d" % (arch, *sys.version_info[:2])
        lib = BASE/tag/"modelkit_live.dylib"
    lib.parent.mkdir(parents=True, exist_ok=True)
    # ビルド失敗時は従来版を残す。制作机で使用中のファイルも直接書き換えない。
    with TemporaryDirectory(dir=lib.parent) as tmp:
        fresh = Path(tmp)/lib.name
        flags = ["-mmacosx-version-min=11.0"] if bundle else []
        subprocess.run(["clang", "-arch", arch, *flags, "-std=c11", "-O3", "-ffp-contract=off",
                        "-fPIC", "-dynamiclib", "-Wl,-install_name,@rpath/"+lib.name,
                        SOURCE, "-o", fresh], check=True)
        if bundle:
            if source != release.modelkit_source(ROOT):
                raise SystemExit("ビルド中にソースが変わりました。もう一度実行してください")
            info = release.modelkit_stamp(fresh.read_bytes(), source)
            stamp = Path(tmp)/(lib.name+".json")
            stamp.write_text(json.dumps(info, indent=1)+"\n", "utf8")
            fresh.chmod(0o644)
        os.replace(fresh, lib)
        if bundle:
            os.replace(stamp, lib.parent/stamp.name)
    print(lib)
    return lib


def build(bundle=False):
    if bundle and (sys.platform != "darwin" or platform.machine().lower() != "arm64"):
        raise SystemExit("--release は Apple Silicon の macOS で実行してください")
    if sys.platform == "darwin":
        return _mac(bundle)
    BASE.mkdir(parents=True, exist_ok=True)
    where = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([where, "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath"], text=True).strip()
    vc = Path(vs)/"VC/Auxiliary/Build/vcvars64.bat"
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(ROOT/"work/EI15/cache"))
    zig = ROOT/"work/EI15/tools/ziglang/zig.exe"
    with TemporaryDirectory(dir=BASE) as tmp:
        dll = BASE/"win32-amd64-cp313/modelkit_live.dll"
        dll.parent.mkdir(exist_ok=True)
        cmd = ["/nologo","/utf-8","/std:c11","/O2","/MT","/LD",str(SOURCE),"/link","/OUT:"+str(dll)]
        subprocess.run(f'call "{vc}" >nul && cl '+subprocess.list2cmdline(cmd), shell=True,
                       cwd=tmp, check=True)
        for tag, target in (("linux-x86_64-cp312","x86_64-linux-gnu.2.28"),
                            ("darwin-arm64-cp313","aarch64-macos.11.0"),
                            ("darwin-x86_64-cp313","x86_64-macos.11.0")):
            out = BASE/tag
            out.mkdir(exist_ok=True)
            mac = tag.startswith("darwin")
            flags = ["-Wl,-install_name,@rpath/modelkit_live.dylib"] if mac else ["-lm"]
            lib = out/("modelkit_live.dylib" if mac else "modelkit_live.so")
            subprocess.run([zig,"cc","-target",target,"-O3","-ffp-contract=off","-fPIC","-shared",
                            "-g0",SOURCE,*flags,"-o",lib],env=env,cwd=tmp,check=True)
            print(lib)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Apple Silicon用の配布版を作る")
    build(parser.parse_args().release)
