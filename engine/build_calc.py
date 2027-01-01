# Copyright (c) 2026 Lida
"""OS03 計算だけの共有ライブラリを作る。ツールの取得はしない。

python engine/build_calc.py            この端末用（Linux・macOS）。c++ または HALO_CXX を使う
python engine/build_calc.py --out work/OS03/local    配布版を残し、指定先の <OS>-<CPU>/ に作る
python engine/build_calc.py --cross    WindowsのEI15のZigで、Linux x64用とmacOS arm64用を作る
結果は bin/calc/<OS>-<CPU>/。Windows用は engine/build.cmd の halo_core.dll に含まれる。
"""
import argparse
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
from halo.core import calc

# 積和の融合を止め、CPUによる丸めの違いを増やさない。
FLAGS = ["-std=c++17", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-fvisibility=hidden"]
CROSS = {"linux-amd64": "x86_64-linux-gnu.2.28", "darwin-arm64": "aarch64-macos.11.0"}


def compiler(target, cross):
    if cross:
        zig = ROOT / "work/EI15/tools/ziglang/zig.exe"
        if sys.platform != "win32" or not zig.is_file():
            raise SystemExit("--cross は Windows と work/EI15 のZigで使います。現地では指定を外してください")
        return [str(zig), "c++", "-target", CROSS[target]]
    if sys.platform == "win32":
        raise SystemExit("Windows用は engine\\build.cmd の halo_core.dll に含まれます。ほかのOS用は --cross を付けてください")
    if target not in calc.FILES:
        raise SystemExit(f"{target} は未対応です")
    exe = os.environ.get("HALO_CXX") or shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not exe:
        raise SystemExit("C++コンパイラがありません。" + ("xcode-select --install" if sys.platform == "darwin" else "sudo apt install g++") + " で入れてください")
    return [exe]


def _install(place, name, data, info):
    """本体と版情報を先に書き切り、版情報を置き換えられなければ本体を戻す。"""
    place.mkdir(parents=True, exist_ok=True)
    dest = place / name
    stage = Path(tempfile.mkdtemp(dir=place, prefix=".calc-"))
    backup = stage / "previous"
    cleanup = True
    try:
        (stage / name).write_bytes(data)
        (stage / "build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n",
                                           "utf8", newline="\n")
        if dest.exists():
            shutil.copy2(dest, backup)
        os.replace(stage / name, dest)
        try:
            os.replace(stage / "build.json", place / "build.json")
        except BaseException:
            try:
                if backup.exists():
                    os.replace(backup, dest)
                else:
                    dest.unlink()
            except OSError as e:
                cleanup = False
                raise RuntimeError(f"計算ライブラリを戻せません。退避先を確認してください {stage}") from e
            raise
    finally:
        if cleanup:
            shutil.rmtree(stage, ignore_errors=True)


def build(target, cross=False, *, out=None):
    """別の場所で作り、できてから差し替える。失敗したら前の版を残す。"""
    cc = compiler(target, cross)
    place = (ROOT / "bin/calc" if out is None else Path(out).resolve()) / target
    source = calc.digest()
    units = [str(ROOT / n) for n in calc.SOURCES if n.endswith(".cpp")]
    env = dict(os.environ)
    if cross:
        env["ZIG_GLOBAL_CACHE_DIR"] = str(ROOT / "work/EI15/cache")
    with tempfile.TemporaryDirectory(prefix="halo_calc_", ignore_cleanup_errors=True) as tmp:
        binary = Path(tmp) / calc.FILES[target]
        # Appleのリンカーでは -s が廃止された。配布時の参照名に一時フォルダを残さない。
        extra = ["-g0"]
        if target.startswith("linux"):
            extra += ["-s", "-pthread"]
        else:
            if cross:
                extra.append("-s")
            extra.append(f"-Wl,-install_name,@rpath/{binary.name}")
        subprocess.run([*cc, *FLAGS, *units, *extra, "-o", str(binary)], env=env, check=True, cwd=tmp)
        version = subprocess.run([*cc[:2 if cross else 1], "--version"], stdout=subprocess.PIPE, encoding="utf8", env=env).stdout.splitlines()[0]
        data = binary.read_bytes()
        if calc.digest() != source:
            raise SystemExit("作っている間にソースが変わりました。もう一度実行してください")
    info = dict(version=calc.VERSION, target=target, compiler=version, flags=FLAGS, source_sha256=source,
                library_sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    _install(place, binary.name, data, info)
    return dict(info, path=str(place / calc.FILES[target]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cross", action="store_true")
    p.add_argument("--out", type=Path, help="出力先の親フォルダ（既定は bin/calc）")
    a = p.parse_args()
    targets = CROSS if a.cross else [calc.target()]
    r = [build(t, a.cross, out=a.out) for t in targets]
    print(json.dumps(r, ensure_ascii=False, indent=1))
