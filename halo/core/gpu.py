# Copyright (c) 2026 Lida
"""OS06 SDL_GPU の描画（bin/gpu）を、これまでの描画DLLと同じ使い方でつなぐ。

Linux は geom.dll() が自動でこれを使う。Windows は環境変数 HALO_RENDER=sdl を付けたときだけ（照合用）。
計算（光線・骨・表情・揺れ）は元のライブラリのまま。水と雨の計算はCPU。DLSS・FSR3は未対応。
macOS は、同じシェーダーを、Vulkan を Metal へ訳す MoltenVK で動かす（絵の照合は M1 Pro。docs/制作Wiki/macOS実機の記録.md）。
"""
import ctypes as ct
import hashlib
import json
import os
import struct
from pathlib import Path
import sys

from .calc import Absent, target

ROOT = Path(__file__).resolve().parents[2]
PLACE = ROOT / "bin/gpu"
VERSION = 1     # engine/halo_gpu.cpp の hg_version と同じ番号
FILES = {"linux-amd64": "libhalo_gpu.so", "win32-amd64": "halo_gpu.dll", "darwin-arm64": "libhalo_gpu.dylib"}
SOURCES = ("engine/halo_gpu.cpp", "engine/halo_view.h")
SHADERS = ("engine/shaders.hlsl", "engine/lighting_post.hlsl", "engine/moving_bounce.hlsl", "engine/wave_surface.hlsl", "engine/vfx.hlsl",
           "engine/temporal.hlsl", "engine/fsr1/ffx_a.h", "engine/fsr1/ffx_fsr1.h", "engine/fsr1/upscale.hlsl")
HOW = "Windowsの制作機で python engine/build_gpu.py"
MAC_VULKAN_DIRS = (Path("/opt/homebrew/lib"), Path("/usr/local/lib"))
VK_DRIVER_KEYS = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES")


def digest(names):
    """ソースの指紋。改行の違いは無視する。"""
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def checked(path, what, names, command):
    """途中までのファイルや古い版を、使う前に見分ける"""
    how = f"{HOW} {command}"
    if command == "shaders" and sys.platform == "darwin":
        how = f"Macで python3 engine/build_gpu.py shaders または{how}"
    try:
        info, data = json.loads(path.with_suffix(path.suffix + ".json").read_text("utf8")), path.read_bytes()
    except (OSError, ValueError):
        raise Absent(f"{what}がありません。{how} を実行してください") from None
    if info.get("version") != VERSION or info.get("sha256") != hashlib.sha256(data).hexdigest():
        raise Absent(f"{what}が壊れているか、版が違います。{how} を実行してください")
    if all((ROOT / n).is_file() for n in names) and info.get("source_sha256") != digest(names):
        raise Absent(f"{what}が今のソースより古い版です。{how} を実行してください")
    return data


def vulkan():
    """macOS だけ。SDL の環境変数は SDL_SetHint より優先される。"""
    for key in ("SDL_VULKAN_LIBRARY", "HALO_VULKAN"):
        value = os.environ.get(key)
        if value:
            if key == "SDL_VULKAN_LIBRARY" and "/" not in value:
                return value  # ファイル名だけならシステムが探す
            if not Path(value).is_file():
                raise Absent(f"{key} の指定先がありません。パスを直すか指定を解除してください（{value}）")
            return value
    sdk = os.environ.get("VULKAN_SDK")
    folders = (Path(sdk) / "lib", *MAC_VULKAN_DIRS) if sdk else MAC_VULKAN_DIRS
    # 変換用SDKのローダーはドライバー指定がある時だけ使う。通常はMoltenVK本体を優先。
    if any(os.environ.get(key) for key in VK_DRIVER_KEYS):
        choices = (("libvulkan.1.dylib", folders), ("libMoltenVK.dylib", folders))
    else:
        choices = (("libMoltenVK.dylib", folders), ("libvulkan.1.dylib", MAC_VULKAN_DIRS))
    for name, dirs in choices:
        for folder in dirs:
            if (folder / name).is_file():
                return str(folder / name)
    return None


def _metal_available():
    """既定の Metal デバイスを取得できるか。描画や窓の作成はしない。"""
    release = ct.CDLL("/usr/lib/libobjc.A.dylib").objc_release
    release.argtypes, release.restype = [ct.c_void_p], None
    create = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal").MTLCreateSystemDefaultDevice
    create.argtypes, create.restype = [], ct.c_void_p
    device = create()
    if not device:
        return False
    release(device)
    return True


def _check_vulkan(path):
    """別の dylib や CPU の違う版を、使用可能と判定しない。"""
    try:
        loader = ct.CDLL(path)
    except OSError as e:
        raise Absent(f"Vulkan ライブラリを開けません（{path}）。{e}") from None
    if not hasattr(loader, "vkGetInstanceProcAddr"):
        raise Absent(f"Vulkan の入口 vkGetInstanceProcAddr がありません（{path}）。MoltenVK または Vulkan ローダーを指定してください")


def open_error(message):
    """Mac の Vulkan 初期化失敗時だけ追加で調べ、元のエラーも残す。"""
    if sys.platform != "darwin" or "Vulkan" not in message:
        return message
    try:
        if not _metal_available():
            return ("このプロセスから Metal の既定GPUを取得できません。Macのデスクトップにログインした状態で"
                    "ターミナルから python3 -m halo doctor --only render --run を試してください。元のエラー：" + message)
    except (OSError, AttributeError):
        pass
    return message


def metal(pack):
    """macOS だけ：シェーダーの束を、Direct3D 11 と同じ絵になる形へ読み替える。画素の段だけで、ファイルは変えない。
    ・粗い傾き（ddx_coarse・ddy_coarse）は Metal に無く、画素ごとの傾きになる。4画素の値を集めて引き算する
    ・精度を守る印（precise）は、MoltenVK が別の関数の呼び出しへ変える。三角形の境目で凹凸が狂い、細い黒線が出るので外す
    ・印を外すと、Metal の高速計算が式をまとめて変形し、乱数（h31）の葉の模様が変わる。印のあった計算の答えを、1つずつ区切る"""
    magic, count = struct.unpack_from("<2I", pack)
    at, out = 8, [pack[:8]]
    for _ in range(count):
        size, slots = struct.unpack_from("<2I", pack, at + 32)
        body = at + 40 + 28 * slots
        code = _coarse(struct.unpack_from(f"<{size // 4}I", pack, body))
        out += [pack[at:at + 32], struct.pack("<2I", 4 * len(code), slots), pack[at + 40:body], struct.pack(f"<{len(code)}I", *code)]
        at = body + size
    if at != len(pack):
        raise Absent("シェーダーの束の長さが合いません")
    return b"".join(out)


def _coarse(w):
    """SPIR-V 1本分。語の並びを受け取り、直した並びを返す"""
    ops, i = [], 5
    while i < len(w):
        ops.append(w[i:i + (w[i] >> 16)])
        i += w[i] >> 16
    code = lambda o: o[0] & 0xffff
    if not any(code(o) == 15 and o[1] == 4 for o in ops):      # 画素の段（Fragment）でない
        return w
    exact = {o[1] for o in ops if code(o) == 71 and o[2] == 42}      # NoContraction の印
    ops = [o for o in ops if not (code(o) == 71 and o[2] == 42)]
    top = w[3]
    if any(code(o) in (213, 214) for o in ops):
        uint = next((o[1] for o in ops if code(o) == 21 and o[2:] == (32, 0)), None)
        head = []
        if uint is None:
            uint, top = top, top + 1
            head.append((4 << 16 | 21, uint, 32, 0))
        lane = range(top, top + 4)      # 定数 0〜3。0・1・2 は4画素の左上・右上・左下、3 は集める範囲（Subgroup）
        head += [(4 << 16 | 43, uint, k, n) for n, k in enumerate(lane)]
        top += 4
        has, fresh = {o[1] for o in ops if code(o) == 17}, []
        for o in ops:
            if code(o) != 17 and has is not None:      # 使う機能の宣言（4画素の値の受け渡し）は、いちばん先のまとまりの終わり
                fresh += [(2 << 16 | 17, c) for c in (61, 68) if c not in has]
                has = None
            if code(o) == 54 and head:      # 型と定数は、最初の関数の前
                fresh += head
                head = []
            if code(o) in (213, 214):
                _, kind, result, value = o
                fresh += [(6 << 16 | 365, kind, top, lane[3], value, lane[0]), (6 << 16 | 365, kind, top + 1, lane[3], value, lane[1 if code(o) == 213 else 2]), (5 << 16 | 131, kind, result, top + 1, top)]
                top += 2
            else:
                fresh.append(o)
        ops = fresh
    if exact:
        ops, top = _apart(ops, top, exact)
    return (*w[:3], top, w[4], *(x for o in ops for x in o))


def _apart(ops, top, exact):
    """exact の番号の答え（32ビットの小数）を、変形がまたげないように区切る。
    答えの並び（ビット）に、必ず0になる数を排他的論理和で重ねる。値は同じだが、変換の側は0と知らず、式をまとめられない。
    0は画素の横位置の符号（位置は負にならない）で、入口で1回だけ作って使い回す。計算ごとに作ると、写実の地面で描画の約1/4を占めた。
    整数へ移して戻すだけでは、省かれて効かなかった"""
    code = lambda o: o[0] & 0xffff
    real = next(o[1] for o in ops if code(o) == 22 and o[2] == 32)
    uint = next((o[1] for o in ops if code(o) == 21 and o[2:] == (32, 0)), None)
    place = next((o[1] for o in ops if code(o) == 71 and o[2:] == (11, 15)), None)      # 画素の位置（FragCoord）
    if sum(code(o) == 54 for o in ops) != 1:
        raise Absent("画素のシェーダーに入口以外の関数があり、計算を区切れません")
    four = next(o[1] for o in ops if code(o) == 23 and o[2:] == (real, 4))
    head = []
    if place is None:      # 位置を使っていないシェーダーには、入力を足す
        kind = next((o[1] for o in ops if code(o) == 32 and o[2:] == (1, four)), None)
        if kind is None:
            kind, top = top, top + 1
            head.append((4 << 16 | 32, kind, 1, four))
        place, top = top, top + 1
        head.append((4 << 16 | 59, kind, place, 1))
        mark = next(k for k, o in enumerate(ops) if code(o) == 71)
        ops = [((o[0] + (1 << 16)), *o[1:], place) if code(o) == 15 else o for o in ops]
        ops.insert(mark, (4 << 16 | 71, place, 11, 15))
    if uint is None:
        uint, top = top, top + 1
        head.append((4 << 16 | 21, uint, 32, 0))
    wide = {o[3]: o[1] for o in ops if code(o) == 23 and o[2] == uint}      # 整数の組。同じ型を2つ作ると誤りになる
    last, spot, x, whole, zero = range(top, top + 5)      # last：定数 31（符号のビットの位置）
    top += 5
    head.append((4 << 16 | 43, uint, last, 31))
    start = [(4 << 16 | 61, four, spot, place), (5 << 16 | 81, real, x, spot, 0), (4 << 16 | 124, uint, whole, x), (5 << 16 | 194, uint, zero, whole, last)]
    bits = {real: (uint, zero)}      # 小数の型 → 同じ幅の整数の型と、0 の組
    for o in ops:
        if code(o) == 23 and o[2] == real and any(code(p) in range(126, 149) and p[1] == o[1] and p[2] in exact for p in ops):
            n = o[3]
            if n not in wide:
                wide[n], top = top, top + 1
                head.append((4 << 16 | 23, wide[n], uint, n))
            bits[o[1]], top = (wide[n], top), top + 1
            start.append((3 + n << 16 | 80, *bits[o[1]], *[zero] * n))
    fresh, inside = [], False
    for o in ops:
        if code(o) == 54 and head:      # 型と定数は、最初の関数の前
            fresh += head
            head = []
        inside = inside or code(o) == 54
        if inside and start and code(o) not in (54, 55, 248, 59, 8, 317):      # 入口の変数の並びのすぐ後
            fresh += start
            start = []
        if 126 <= code(o) <= 148 and o[2] in exact and o[1] in bits:      # 四則・内積など
            kind, result, (whole, zeros) = o[1], o[2], bits[o[1]]
            a, raw, same = range(top, top + 3)
            top += 3
            fresh += [(o[0], kind, a, *o[3:]), (4 << 16 | 124, whole, raw, a), (5 << 16 | 198, whole, same, raw, zeros), (4 << 16 | 124, kind, result, same)]
        else:
            fresh.append(o)
    return fresh, top


def load():
    here = target()
    if here not in FILES:
        raise Absent(f"人物・場面の描画は {here} では未対応です。使える機能は python -m halo doctor で確認できます")
    path = PLACE / here / FILES[here]
    checked(path, "描画ライブラリ", SOURCES, "library")
    pack = checked(PLACE / "shaders.bin", "シェーダーの束", SHADERS, "shaders")
    from ..window import library
    sdl = library()
    if not sdl:
        raise Absent("SDL3 がありません。" + ("brew install sdl3 molten-vk" if sys.platform == "darwin" else "python engine/setup_sdl.py を実行してください"))
    moltenvk = vulkan() if sys.platform == "darwin" else None
    if sys.platform == "darwin" and not moltenvk:
        raise Absent("MoltenVK がありません。brew install molten-vk を実行するか、環境変数 HALO_VULKAN に libMoltenVK.dylib の場所を書いてください")
    if moltenvk:
        _check_vulkan(moltenvk)
    from .mac_tk import before_sdl
    before_sdl()
    try:
        s = ct.CDLL(sdl, ct.RTLD_GLOBAL)      # 先に開いておくと、描画ライブラリが同じ物を使う
        if moltenvk:
            s.SDL_SetHint.argtypes = [ct.c_char_p] * 2
            s.SDL_SetHint(b"SDL_VULKAN_LIBRARY", moltenvk.encode())
        d = ct.CDLL(str(path))
    except OSError as e:
        raise Absent(f"描画ライブラリを開けません：{e}") from None
    if d.hg_version() != VERSION:
        raise Absent(f"描画ライブラリの版が違います。{HOW} library を実行してください")
    d.hc_error.restype = d.hg_info.restype = ct.c_char_p
    if sys.platform == "darwin":
        pack = metal(pack)
    d.hg_shaders(pack, len(pack))
    return d


class Pair:
    """計算の関数は元のライブラリへ、描画の関数（hr_・hg_）は SDL_GPU 版へ渡す"""
    def __init__(s, base):
        s.__dict__.update(base=base, gpu=None, why=None, failed_config=None, sound=None)

    def draw(s):
        if s.gpu is not None:
            return s.gpu
        # hasattr のたびに同じ失敗を繰り返さない。Macで指定先を直したら再試行する。
        config = ()
        if sys.platform == "darwin":
            config = tuple(os.environ.get(k) for k in ("HALO_SDL", "SDL_VULKAN_LIBRARY", "HALO_VULKAN", "VULKAN_SDK", *VK_DRIVER_KEYS))
        if s.why is not None and config == s.failed_config:
            raise Absent(s.why)
        try:
            s.gpu = load()
        except Absent as e:
            s.why, s.failed_config = str(e), config
            raise
        s.why = s.failed_config = None
        return s.gpu

    def __getattr__(s, name):
        if name == "hc_error":
            return s.error
        if name.startswith(("hr_", "hg_")) or name in ("hd_set", "hw_stats"):
            d = s.draw()
            try:
                f = getattr(d, name)
            except AttributeError:
                raise Absent(f"{name} はありません。この機能は SDL_GPU の描画では未対応です") from None
            s.__dict__[name] = f
            return f
        if name.startswith("ha_") and sys.platform != "win32" and not hasattr(s.base, name):      # 音の再生は SDL3（OS07）。空の計算（ha_sky）は元のライブラリ
            if s.sound is None:
                from .native import load as native
                s.__dict__["sound"] = native("sound")
            f = s.__dict__[name] = getattr(s.sound, name)
            return f
        if name.startswith(("hw_", "hd_")):
            raise Absent(f"{name} はありません。窓は halo/window.py の Sdl を使います")
        f = getattr(s.base, name)
        if name.startswith("h"):
            s.__dict__[name] = f        # 次からは探さない
        return f

    def error(s):
        return (s.gpu.hc_error() if s.gpu is not None else b"") or s.base.hc_error()


def wanted():
    return sys.platform != "win32" or os.environ.get("HALO_RENDER") == "sdl"


def lack(what, text):
    """機能が無いときの案内。DLLの作り直しで直るのは Windows の Direct3D 版だけ"""
    return f"{what}は、SDL_GPU の描画では使えません。Windows で描くか、設計から外してください" if wanted() else text
