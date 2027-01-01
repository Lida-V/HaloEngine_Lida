"""任意の制作機能。明示実行だけで取得し、固定版を work 内へ展開する。Windows x64 と macOS（Apple シリコン）、Python 3.13 用。"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parents[1] / "work/geo4"
MAC = sys.platform == "darwin"
SITE = BASE / ("darwin" if MAC else "local")            # halo/geo/__init__.py の SITE と同じ
WHEELS = {
    "libigl-2.6.3-cp312-abi3-macosx_11_0_arm64.whl": "da3c62c50103be9b192bc76bbcb9e5031d80a2cf209b3ef0a0cf0060750088d9",
    "ipctk-1.6.2-cp313-cp313-macosx_11_0_arm64.whl": "e452e0ee1ec699355fda9d5b78cbafeb41a51598882b45ca8f2f8965bd0c41fd",
    "manifold3d-4.0.0-cp313-cp313-macosx_11_0_arm64.whl": "3d760809550b6c9e442abd983826ad5eeb17b13e178f76c3de7891e1e9d96ddc",
} if MAC else {
    "libigl-2.6.3-cp312-abi3-win_amd64.whl": "1d91745ed0e78c56a04539e3231ce6faff49ae0dbe123caa2034e1886fcb2e7d",
    "ipctk-1.6.2-cp313-cp313-win_amd64.whl": "372fdf4aece6508edb56948391ff770706b56dabb02bde85216737c7ec0a0a53",
    "manifold3d-4.0.0-cp313-cp313-win_amd64.whl": "44908eea96f3e1ee6e59892c2f5e8e530ea59c7e05f6f590376cb68199f9efd7",
}
FILES = WHEELS | {                                      # meshoptimizer は簡略化のソースだけを取り、この端末で作る
    "LICENSE.md": "f03037ca7bad1e3eb7f4a63fa6084a8baabd5ba30d3c239a9a7f35705d873e26",
    "meshoptimizer.h": "e3688ef553f603391747895a5c221ef1528574cc7f8173782417a96cb531f61b",
    "simplifier.cpp": "719303b6970398631e30724e8eebc6cd2e7e08b67fe8ab7cbf7eecafdaa08616",
}


def get(name):
    path = BASE / "audit" / name
    if not path.exists():
        if name.endswith(".whl"):
            package, version = name.split("-")[:2]
            meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30))
            url = next(d["url"] for d in meta["urls"] if d["filename"] == name)
        else:
            url = "https://raw.githubusercontent.com/zeux/meshoptimizer/v1.3/" + ("" if name == "LICENSE.md" else "src/") + name
        data = urllib.request.urlopen(url, timeout=60).read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"SHA-256 が異なります {name}")
    if not path.exists():
        path.write_bytes(data)
    return path


def install():
    ready = sys.maxsize > 2**32 if sys.platform == "win32" else MAC and platform.machine() == "arm64"
    if not ready or sys.version_info[:2] != (3, 13):
        raise SystemExit("Windows x64 か macOS（Apple シリコン）の、CPython 3.13 用です")
    (BASE / "audit").mkdir(parents=True, exist_ok=True)
    SITE.mkdir(exist_ok=True)
    for name in FILES:
        path = get(name)
        if name == "LICENSE.md":
            (SITE / "meshoptimizer.LICENSE").write_bytes(path.read_bytes())
        if not name.endswith(".whl"):
            continue
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith("/"):
                    continue
                if name.startswith("libigl") and n not in (
                    "igl/__init__.py", "igl/pyigl_core.pyd", "igl/pyigl_core.abi3.so", "igl/pyigl_core.pyi"
                ) and "/licenses/" not in n:
                    continue
                p = SITE / n.split(".data/platlib/")[-1]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(n))
    if MAC:
        # 積和をまとめると、Windows版と最後の桁が変わる
        subprocess.run(["xcrun", "clang++", "-O2", "-std=c++17", "-ffp-contract=off", "-DNDEBUG", "-fvisibility=default", "-dynamiclib",
                        "-mmacosx-version-min=11.0", "-Wl,-install_name,@rpath/libhalo_meshopt.dylib", str(BASE / "audit/simplifier.cpp"),
                        "-o", str(SITE / "libhalo_meshopt.dylib")], check=True)
        return
    subprocess.run(["cmd.exe", "/d", "/c", "build_geo.cmd"], cwd=Path(__file__).resolve().parent, check=True)


if __name__ == "__main__":
    install()
