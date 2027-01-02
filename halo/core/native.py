# Copyright (c) 2026 Lida
"""計算の高速版（布の交差・破砕・貫通検査・足跡の地面・音の合成）と音の再生を、OSに合わせて開く。

Windows は従来の DLL（bin と work/geo4/local）。Linux・macOS は bin/native/<OS-CPU>（python engine/build_native.py）。
どのOSも同じ C++ から作る。macOS は Apple Silicon の実機で確かめた（docs/制作Wiki/macOS実機の記録.md）。
"""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

from .calc import Absent, target

ROOT = Path(__file__).resolve().parents[2]
PLACE = ROOT / "bin/native"
VERSION = 1
SHIM = "engine/arm/emmintrin.h"       # x86 以外で使う命令の置き換え
PFFFT = tuple(sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "engine/pffft").rglob("*") if p.suffix in (".c", ".h")))
SOURCES = dict(contact=("engine/halo_contact.cpp", SHIM), rubble=("engine/halo_rubble.cpp", "engine/halo_rubble_core.h"),
               pierce=("engine/halo_pierce.cpp",), scan=("engine/halo_scan.cpp",),
               footprint=("engine/halo_footprint.cpp", "engine/halo_footprint.inl", "engine/halo_api.h"),      # Windows は halo_core.dll に入っている
               audio_mix=("engine/halo_audio_mix.cpp", "engine/halo_echo.cpp", "engine/halo_audio_fft.cpp", "engine/halo_audio_fft.h", "engine/halo_echo_mesh.inl", SHIM, *PFFFT),
               hearing=("engine/halo_hearing.cpp",),      # 立体音響（AU114〜119）
               sound=("engine/halo_sound_sdl.cpp",))      # 音の再生。Windows は halo_core.dll の XAudio2
WINDOWS = dict(contact="bin/halo_contact.dll", rubble="bin/halo_rubble.dll", pierce="bin/halo_pierce.dll", scan="bin/halo_scan.dll", footprint="work/OS07/halo_footprint.dll", audio_mix="bin/halo_audio_mix.dll", hearing="bin/halo_hearing.dll",
               sound="work/OS07/halo_sound.dll")       # Windows 用は照合だけに使う
HOW = dict(contact="engine/build_contact.cmd", rubble="engine/build_rubble.cmd", pierce="engine/build_pierce.cmd", scan="engine/build_scan.cmd", footprint="python engine/build_native.py footprint", audio_mix="engine/build_audio.cmd", hearing="engine/build_hearing.cmd", sound="python engine/build_native.py sound")
TARGETS = ("linux-amd64", "darwin-arm64")


def digest(name):
    """ソースの指紋。改行の違いは無視する。"""
    h = hashlib.sha256()
    for n in SOURCES[name]:
        h.update(n.encode() + b"\0" + (ROOT / n).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def path(name, here=None):
    here = here or target()
    if here.startswith("win32"):
        p = ROOT / WINDOWS[name]
        if name == "contact" and not p.is_file():
            legacy = ROOT / "work/geo4/local/halo_contact.dll"
            if legacy.is_file():
                return legacy
        return p
    return PLACE / here / f"libhalo_{name}{'.dylib' if here.startswith('darwin') else '.so'}"


def how(name):
    return HOW[name] if sys.platform == "win32" else "python engine/build_native.py"


def load(name, file=None):
    """file は試験で別の版を指すとき。無い・古い・壊れているときは Absent。OSError を待たずに、直し方を付けて返す。"""
    p, here = Path(file or path(name)), target()
    if sys.platform != "win32":
        if here not in TARGETS:
            raise Absent(f"{name} の高速版は {here} では未対応です")
        try:
            info, data = json.loads(p.with_suffix(p.suffix + ".json").read_text("utf8")), p.read_bytes()
        except (OSError, ValueError):
            raise Absent(f"{name} の高速版がありません。{how(name)} を実行してください") from None
        # 途中までのファイルを開くと、例外になる前にプロセスが落ちることがある。先に中身を照合する。
        if info.get("version") != VERSION or info.get("sha256") != hashlib.sha256(data).hexdigest():
            raise Absent(f"{name} の高速版が壊れているか、版が違います。{how(name)} を実行してください")
        if all((ROOT / n).is_file() for n in SOURCES[name]) and info.get("source_sha256") != digest(name):
            raise Absent(f"{name} の高速版が今のソースより古い版です。{how(name)} を実行してください")
    elif not p.is_file():
        raise Absent(f"{name} の高速版がありません。{how(name)} を実行してください")
    if name == "sound":
        from ..window import library
        sdl = library()
        if not sdl:
            raise Absent("SDL3 がありません。" + ("brew install sdl3" if sys.platform == "darwin" else "python engine/setup_sdl.py を実行してください"))
        try:
            ct.CDLL(sdl, ct.RTLD_GLOBAL)      # 先に開いておくと、音の部品が同じ物を使う
        except OSError as e:
            raise Absent(f"SDL3 を開けません：{e}") from None
    try:
        return ct.CDLL(str(p))
    except OSError as e:
        raise Absent(f"{name} の高速版を開けません：{e}") from None
