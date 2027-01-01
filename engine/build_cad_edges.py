"""任意のCAD検査用Rust版。既存のRS02と同じコンパイラとクロスビルド設定を使う。"""
import argparse
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from build_rs import ROOT, compile_lib, rustc


def build(target):
    os,arch = {"linux":("linux","x86_64"),"macos":("darwin","arm64")}.get(
        target,(sys.platform,platform.machine().lower()))
    name = {"win32":"cad_edges.dll","linux":"libcad_edges.so","darwin":"libcad_edges.dylib"}[os]
    base = ROOT/"work/NS09"
    base.mkdir(exist_ok=True,parents=True)
    dest = base/(os+"-"+arch)
    with TemporaryDirectory(dir=base) as tmp:
        out = Path(tmp)/name
        args = [rustc(),"--edition=2021","--crate-type=cdylib","-O",str(ROOT/"engine/cad_edges.rs"),
                f"--remap-path-prefix={ROOT}=.","-o",str(out)]
        if os=="darwin":
            args.append("-Clink-arg=-Wl,-install_name,@rpath/"+name)
        compile_lib(args,target_platform=target)
        dest.mkdir(exist_ok=True)
        out.replace(dest/name)
    print(dest/name)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    for target in ("linux","macos"):
        group.add_argument("--"+target,dest="target",action="store_const",const=target)
    build(cli.parse_args().target)
