# Copyright (c) 2026 Lida
"""OS03 計算だけの共有ライブラリ（光線・最近点・骨・表情・揺れ・空）。Linux・macOS で geom.dll() が使う。

Windows は同じソースを含む bin/halo_core.dll を使う。作り直しは python engine/build_calc.py。
描画・窓・音の関数は入っていない。呼ぶと理由を返す。
"""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1     # engine/halo_calc.cpp の hc_calc と同じ番号
SOURCES = tuple("engine/" + n for n in ("halo_calc.cpp", "halo_tree.inl", "halo_api.h", "crest_sheet.inl", "halo_shape.cpp",
                                         "halo_sway.cpp", "live_pose.inl", "halo_sky.cpp", "halo_instances.cpp"))
FILES = {"linux-amd64": "libhalo_calc.so", "darwin-arm64": "libhalo_calc.dylib"}
HOW = "python engine/build_calc.py"


class Absent(AttributeError, RuntimeError):
    """描画側の関数を呼んだ。getattr(d, 名前, None) と hasattr は、これまで通り「無い」と扱う。"""


class Library(ct.CDLL):
    def __getattr__(s, name):
        try:
            return super().__getattr__(name)
        except AttributeError as e:
            if name.startswith("_"):
                raise
            raise Absent(f"{name} はありません。描画・窓・音の再生は、このOSでは未対応です。使える機能は python -m halo doctor で確認できます") from e


def target():
    cpu = platform.machine().lower()
    return f"{sys.platform}-{dict(x86_64='amd64', aarch64='arm64').get(cpu, cpu)}"


def digest():
    """ソースの指紋。改行の違いは無視する。"""
    h = hashlib.sha256()
    for name in SOURCES:
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def load(place=None):
    here = target()
    if here not in FILES:
        raise RuntimeError(f"計算ライブラリは {here} に未対応です")
    place = ROOT / "bin/calc" / here if place is None else Path(place)
    path = place / FILES[here]
    try:
        info = json.loads((place / "build.json").read_text("utf8"))
        data = path.read_bytes()
    except (OSError, ValueError) as e:
        raise RuntimeError(f"計算ライブラリがありません。{HOW} を実行してください") from e
    # 途中までのファイルを開くと、例外になる前にプロセスが落ちることがある。先に中身を照合する。
    if info.get("target") != here or info.get("version") != VERSION or info.get("library_sha256") != hashlib.sha256(data).hexdigest():
        raise RuntimeError(f"計算ライブラリが壊れているか、版が違います。{HOW} を実行してください")
    if all((ROOT / n).is_file() for n in SOURCES) and info.get("source_sha256") != digest():
        raise RuntimeError(f"計算ライブラリが今のソースより古い版です。{HOW} を実行してください")
    d = Library(str(path))
    if d.hc_calc() != VERSION:
        raise RuntimeError(f"計算ライブラリの版が違います。{HOW} を実行してください")
    return d
