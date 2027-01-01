# Copyright (c) 2026 Lida
"""計算の高速版（布の交差・破砕・貫通検査・音の合成）と音の再生の、Linux 用と macOS 用（仮）を作る。

    python engine/build_native.py            Windows の制作機では両方を作る（EI15 の Zig。取得はしない）。Linux・macOS ではその端末用（c++ と cc が必要）
    python engine/build_native.py contact    1つだけ
    python engine/build_native.py --jobs 1 --out work/OS07/local    1つずつ別の場所に作る

Windows 用は従来どおり engine/build_contact.cmd・build_rubble.cmd・build_pierce.cmd・build_audio.cmd。ソースは共通。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from halo.core import native
from halo.core.calc import target

ZIG = {"win32-amd64": "x86_64-windows-gnu", "linux-amd64": "x86_64-linux-gnu.2.28", "darwin-arm64": "aarch64-macos.11.0"}
# 積和の融合を止め、OSとCPUによる丸めの違いを増やさない。
COMMON = ["-O2", "-g0", "-fPIC", "-ffp-contract=off", "-fvisibility=hidden"]
# ソースは Windows の公開の印のまま。ほかのOSでは、印をそのOSの物に読み替える。
MARK = ["-D__declspec(x)=__attribute__((visibility(\"default\")))"]


def build(name, to, shim=False):
    """shim：x86 でも置き換えた命令で作る（試験用）。→ 中身"""
    return _compile(name, to, shim)[0]


def _compile(name, to, shim=False):
    cross = sys.platform == "win32"
    env = dict(os.environ)
    if cross:
        zig = ROOT / "work/EI15/tools/ziglang/zig.exe"
        if not zig.is_file():
            raise SystemExit("work/EI15 の Zig がありません")
        env["ZIG_GLOBAL_CACHE_DIR"] = str(ROOT / "work/EI15/cache")
        cxx, cc = ([str(zig), k, "-target", ZIG[to]] for k in ("c++", "cc"))
    else:
        cxx, cc = ([os.environ.get(v) or shutil.which(k) or k] for v, k in (("HALO_CXX", "c++"), ("HALO_CC", "cc")))
    mac, before = to.startswith("darwin"), native.digest(name)
    inc = ["-I", str(ROOT / "engine/arm")] if mac or shim else []
    with tempfile.TemporaryDirectory(prefix="halo_native_", ignore_cleanup_errors=True) as t:
        out, objects = Path(t) / native.path(name, to).name, []
        if name == "audio_mix":
            pf = ROOT / "engine/pffft"
            use = ["-I", str(pf / "include/pffft"), "-DPFFFT_STATIC_DEFINE"]      # PFFFT は自分で CPU ごとの命令を持つ
            inc += use
            for c in ("pffft.c", "pffft_common.c"):
                objects.append(str(Path(t) / (c + ".o")))
                subprocess.run([*cc, *COMMON, "-std=c11", "-DNDEBUG", "-DPFFFT_COMMON_NO_DOUBLE", *use, "-c", str(pf / "src" / c), "-o", objects[-1]], env=env, check=True, cwd=t)
        extra = []
        if name == "sound":      # SDL3 は開いた後の物を使う。Mac では置き場所が端末で違うので、つながずに作る
            lib = None if mac else ROOT / "bin/sdl" / to / ("SDL3.dll" if to.startswith("win") else "libSDL3.so.0")
            if lib:
                shutil.copy2(lib, Path(t) / lib.name)
            extra = [str(Path(t) / lib.name)] if lib else ["-Wl,-undefined,dynamic_lookup"]
        units = [str(ROOT / n) for n in native.SOURCES[name] if n.endswith(".cpp")]
        strip = [] if mac and not cross else ["-s"]  # Apple のリンカーでは -s は廃止
        subprocess.run([*cxx, "-std=c++17", *COMMON, *([] if to.startswith("win") else MARK), *inc, "-shared", *units, *objects, *extra, *strip,
                        *([f"-Wl,-install_name,@rpath/{out.name}"] if mac else [] if to.startswith("win") else ["-pthread"]), "-o", str(out)], env=env, check=True, cwd=t)
        data = out.read_bytes()
    if native.digest(name) != before:
        raise SystemExit("作っている間にソースが変わりました。もう一度実行してください")
    return data, before


def save(name, to, *, out=None):
    data, source = _compile(name, to)
    p = native.path(name, to)
    if out is not None:
        p = Path(out).resolve() / to / p.name
    p.parent.mkdir(parents=True, exist_ok=True)
    fresh = p.with_suffix(".next")
    fresh.write_bytes(data)
    os.replace(fresh, p)
    info = dict(version=native.VERSION, target=to, sha256=hashlib.sha256(data).hexdigest(), source_sha256=source, bytes=len(data))
    if to.startswith("darwin") and sys.platform != "darwin":
        info["note"] = "クロスビルド。macOS実機での確認は別途必要"
    p.with_suffix(p.suffix + ".json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", "utf8", newline="\n")
    if name == "audio_mix":
        shutil.copy2(ROOT / "engine/pffft/NOTICE.txt", p.parent / "libhalo_audio_mix.NOTICE.txt")
    return dict(file=str(p if out is not None else p.relative_to(ROOT)), bytes=len(data))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="*", metavar="部品", help="省略すると全部。" + "、".join(native.SOURCES))
    p.add_argument("--jobs", type=int, default=4, help="同時に作る数（低負荷なら1）")
    p.add_argument("--out", type=Path, help="指定したフォルダの <OS>-<CPU>/ に出力")
    a = p.parse_args()
    if a.jobs < 1:
        p.error("--jobs は1以上で指定してください")
    names = list(dict.fromkeys(a.name or native.SOURCES))
    for name in names:
        if name not in native.SOURCES:
            p.error(f"知らない部品です: {name}")
    to = native.TARGETS if sys.platform == "win32" else (target(),)
    jobs = [(n, t) for n in names for t in (*to, *(["win32-amd64"] if n == "sound" and sys.platform == "win32" else []))]
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(lambda job: save(*job, out=a.out), jobs))
    print(json.dumps(rows, ensure_ascii=False, indent=1))
