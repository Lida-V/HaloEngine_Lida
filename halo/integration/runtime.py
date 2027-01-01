"""EI15 開発用ビルドと展開版を混ぜない。ネイティブ読込前に破損を検査する。"""
from pathlib import Path
import hashlib
import json
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "ei-manifest.json"
PAIRS = {
    "windows-x64": ("halo_rapier.dll", "rapier3d_f64_ffi.dll"),
    "linux-x64": ("libhalo_rapier.so", "librapier3d_f64_ffi.so"),
    "macos-arm64": ("libhalo_rapier.dylib", "librapier3d_f64_ffi.dylib"),
}


def host():
    os = {"win32":"windows","linux":"linux","darwin":"macos"}.get(sys.platform,sys.platform)
    arch = platform.machine().lower()
    if arch in ("x86_64","amd64"):
        arch = "x64"
    elif arch == "aarch64":
        arch = "arm64"
    return f"{os}-{arch}"


def verify(native_only=False):
    if not MANIFEST.exists():
        if (ROOT/"bin/rapier").exists() or (ROOT/"LICENSES/inventory.json").exists():
            raise FileNotFoundError("展開版の ei-manifest.json がありません。新規フォルダに再展開してください")
        return None
    report = json.loads(MANIFEST.read_bytes())
    if not isinstance(report,dict):
        raise ValueError("EI15 ファイル一覧の形式が不正です")
    if report.get("format") != 1 or report.get("target") != host() or host() not in PAIRS:
        raise RuntimeError(f"実行環境 {host()} と展開版 {report.get('target')} が一致しません")
    files = report.get("files")
    native = ["bin/rapier/"+name for name in PAIRS[host()]]
    required = native + ["projects/ei_storm/storm.json","halo/integration/storm.py"]
    required += ["LICENSES/inventory.json", "LICENSES/Apache-2.0-rapier.txt", "projects/ei_storm/fire.json"]
    if host()=="windows-x64":
        required += ["bin/halo_core.dll", "engine/shaders.hlsl", "halo/vfx/patterns.npy"]
    if not isinstance(files,dict) or not set(required)<=files.keys():
        raise ValueError("EI15 ファイル一覧の必須項目がありません")
    for name in native if native_only else files:
        if not name or ":" in name or chr(92) in name or set(name.split("/")) & {"",".",".."}:
            raise ValueError(f"展開版の相対パスを確認してください {name}")
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(f"展開版に必要なファイルがありません {name}")
        expected = files[name]
        if not isinstance(expected,dict) or type(expected.get("size")) is not int or not isinstance(expected.get("sha256"),str):
            raise ValueError(f"ファイル一覧のサイズまたはハッシュが不正です {name}")
        if (path.stat().st_size != expected["size"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]):
            raise RuntimeError(f"ファイルが不完全です。新規フォルダに再展開してください {name}")
    return report


def linux_build(parallel=False):
    """Windowsからの検証用ビルドを共有のEI03と分ける。"""
    return ROOT/'work/EI16/ei16h-native'/('parallel' if parallel else 'serial')


def bridge(parallel=False):
    target = host()
    if target not in PAIRS:
        raise RuntimeError(f"Rapier未対応のOSまたはCPUです {target}")
    name = PAIRS[target][0]
    if verify(native_only=True):
        return ROOT/"bin/rapier"/name
    base = ROOT/("work/EI16/parallel" if parallel else "work/EI03/native/target")
    if target == "linux-x64" and not (base/"release"/name).is_file():
        if (linux_build(parallel)/"x86_64-unknown-linux-gnu"/"release"/name).is_file():
            base=linux_build(parallel)
        base = base/"x86_64-unknown-linux-gnu"
    return base/"release"/name
