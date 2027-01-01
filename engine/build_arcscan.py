"""Build the optional AP08 interval checker in the local working directory."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root/"work/arcscan"
    folder.mkdir(exist_ok=True,parents=True)
    if "--cross" in sys.argv:
        import os
        from build_calc import compiler, CROSS, FLAGS
        for target in CROSS:
            suffix = ".so" if target.startswith("linux") else ".dylib"
            subprocess.run([*compiler(target,True),*FLAGS,"-pthread","-g0","-s","engine/halo_arcscan.cpp",
                            "-o",str(folder/("libhalo_arcscan3"+suffix))],check=True,cwd=root,
                           env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(root/"work/EI15/cache")))
    elif sys.platform=="win32":
        subprocess.run([str(root/"engine/build_arcscan.cmd")],cwd=root,check=True)
    else:
        mac = sys.platform=="darwin"
        path = folder/("libhalo_arcscan3.dylib" if mac else "libhalo_arcscan3.so")
        subprocess.run(["clang++" if mac else "g++","-std=c++17","-O3","-fPIC","-pthread",
                        "-dynamiclib" if mac else "-shared","engine/halo_arcscan.cpp","-o",str(path)],
                       cwd=root,check=True)


if __name__=="__main__":
    main()

