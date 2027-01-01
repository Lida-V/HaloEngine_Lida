# Copyright (c) 2026 Lida
"""OS04 窓と入力。Windows・macOS・Linux で同じ使い方にする。

    python -m halo window               入力の確認画面（鍵盤・マウス・コントローラー・文字入力）
    python -m halo play 作品 --window sdl  Windowsで、ゲームをSDL3の窓に出す（試験版）

Direct3D は従来の窓（engine/halo_window.cpp）。描いた絵をGPUの中で渡す。Windows の既定。
Sdl は SDL3 の窓。絵を配列で受け取るので、描画の方式によらず使える。
どちらも poll(i) で play.Input と同じ並びへ書く。押したキーは Windows の仮想キー番号にそろえる。
"""
import ctypes as ct
import ctypes.util
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = (3, 4, 0)     # これより古いSDL3は使わない
FILES = {"win32": "SDL3.dll", "darwin": "libSDL3.dylib"}
KINDS = ("native", "sdl")


class Input(ct.Structure):
    """engine/halo_window.cpp・halo/play.py の Input と同じ並び。"""
    _fields_ = [("down", ct.c_uint8 * 256), ("hit", ct.c_uint8 * 256), ("dx", ct.c_float), ("dy", ct.c_float), ("wheel", ct.c_float)] + [
        (n, ct.c_int) for n in ("left", "right", "w", "h", "closed", "focused")]


# ---- 従来の窓 ----

class Direct3D:
    kind = "native"

    def __init__(s, d):
        s.d = d
        d.hw_open.argtypes = [ct.c_int, ct.c_int, ct.c_wchar_p, ct.c_int]
        d.hw_title.argtypes = [ct.c_wchar_p]

    def open(s, w, h, title, show=1): return bool(s.d.hw_open(w, h, title, int(show)))
    def poll(s, i): return bool(s.d.hw_poll(ct.byref(i)))
    def title(s, text): s.d.hw_title(text)
    def minimized(s): return bool(s.d.hw_minimized())
    def mode(s, full, w, h): return bool(s.d.hw_mode(int(full), w, h))
    def close(s): s.d.hw_close()

    def overlay(s, image=None):
        """絵の上に重ねる (高さ, 幅, 4) uint8。None で消す"""
        s.d.hd_set.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]
        s.over = None if image is None else np.ascontiguousarray(image, np.uint8)
        s.d.hd_set(*((0, 0, None) if image is None else (image.shape[1], image.shape[0], s.over.ctypes.data)))

    def present(s, draw, vsync):
        """draw(read) で描き、文字を重ねて出す。戻り値：(出せたか, 描き終えた時刻)"""
        draw(False)
        s.d.hd_draw()
        t = time.perf_counter()
        return bool(s.d.hw_show(int(vsync))), t


# ---- SDL3 ----

QUIT, SIZE, FOCUS_IN, FOCUS_OUT, CLOSE, FILLED, FOCUSED = 0x100, 0x207, 0x20e, 0x20f, 0x210, 0x217, 0x200
KEY_DOWN, KEY_UP, EDITING, TEXT = 0x300, 0x301, 0x302, 0x303
MOTION, PRESS, RELEASE, WHEEL = 0x400, 0x401, 0x402, 0x403
PAD_DOWN, PAD_UP, PAD_ADDED, PAD_REMOVED = 0x651, 0x652, 0x653, 0x654
VIDEO, GAMEPAD = 0x20, 0x2000
FULLSCREEN, HIDDEN, RESIZABLE, MINIMIZED, DENSE, VULKAN = 0x1, 0x8, 0x20, 0x40, 0x2000, 0x10000000
RGB24, STREAMING, CENTERED = 0x17101803, 1, 0x2FFF0000

_HEAD = [("type", ct.c_uint32), ("reserved", ct.c_uint32), ("timestamp", ct.c_uint64), ("window", ct.c_uint32)]


def _event(name, *fields): return type(name, (ct.Structure,), {"_fields_": _HEAD + list(fields)})


WindowEvent = _event("WindowEvent", ("data1", ct.c_int32), ("data2", ct.c_int32))
KeyEvent = _event("KeyEvent", ("which", ct.c_uint32), ("scancode", ct.c_int32), ("key", ct.c_uint32), ("mod", ct.c_uint16), ("raw", ct.c_uint16), ("down", ct.c_bool), ("repeat", ct.c_bool))
MotionEvent = _event("MotionEvent", ("which", ct.c_uint32), ("state", ct.c_uint32), ("x", ct.c_float), ("y", ct.c_float), ("xrel", ct.c_float), ("yrel", ct.c_float))
ButtonEvent = _event("ButtonEvent", ("which", ct.c_uint32), ("button", ct.c_uint8), ("down", ct.c_bool), ("clicks", ct.c_uint8), ("padding", ct.c_uint8), ("x", ct.c_float), ("y", ct.c_float))
WheelEvent = _event("WheelEvent", ("which", ct.c_uint32), ("x", ct.c_float), ("y", ct.c_float), ("direction", ct.c_int32), ("mouse_x", ct.c_float), ("mouse_y", ct.c_float), ("integer_x", ct.c_int32), ("integer_y", ct.c_int32))
TextEvent = _event("TextEvent", ("text", ct.c_char_p), ("start", ct.c_int32), ("length", ct.c_int32))
PadEvent = type("PadEvent", (ct.Structure,), {"_fields_": _HEAD[:3] + [("which", ct.c_uint32)]})
PadButtonEvent = type("PadButtonEvent", (ct.Structure,), {"_fields_": PadEvent._fields_ + [("button", ct.c_uint8), ("down", ct.c_bool)]})


class Event(ct.Union):
    _fields_ = [("type", ct.c_uint32), ("w", WindowEvent), ("key", KeyEvent), ("motion", MotionEvent), ("button", ButtonEvent),
                ("wheel", WheelEvent), ("text", TextEvent), ("pad", PadEvent), ("pad_button", PadButtonEvent), ("padding", ct.c_uint8 * 128)]


class Rect(ct.Structure):
    _fields_ = [(n, ct.c_int) for n in "xywh"]


# SDLのキー → Windowsの仮想キー番号。左右のShiftなどは同じ番号へまとめる。
_K = 0x40000000
VK = {13: 13, 27: 27, 8: 8, 9: 9, 32: 32, 0x7f: 46, _K | 0x48: 19, _K | 0x49: 45, _K | 0x4a: 36, _K | 0x4b: 33, _K | 0x4d: 35, _K | 0x4e: 34,
      _K | 0x4f: 39, _K | 0x50: 37, _K | 0x51: 40, _K | 0x52: 38, _K | 0x58: 13, _K | 0x62: 96,
      _K | 0xe0: 17, _K | 0xe1: 16, _K | 0xe2: 18, _K | 0xe4: 17, _K | 0xe5: 16, _K | 0xe6: 18}
VK |= {ord(c): v for c, v in zip("[]\\;=,-./`'", (219, 221, 220, 186, 187, 188, 189, 190, 191, 192, 222))}
VK |= {ord(c): ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"}
COMMAND = 0x0c00                       # ⌘（左右）
MAC_F = {ord(c): 112 + k for k, c in enumerate("1234567890")}      # ⌘1〜⌘9・⌘0 → F1〜F10。Mac の標準設定では、Fキーは fn と一緒に押さないと届かない
VK |= {_K | (0x3a + k): 112 + k for k in range(12)} | {_K | (0x59 + k): 97 + k for k in range(9)}

# コントローラー：ボタン → 仮想キー（跳ぶ・調べる・始め直す・方向）
PAD_KEYS = {0: 32, 1: ord("E"), 6: 13, 11: 38, 12: 40, 13: 37, 14: 39}
STICK, HURRY, REST = .35, .85, .15     # 歩く・走る・遊びとみなす傾き
TURN = 500.                             # 右スティックをいっぱいに倒したときの、カメラの速さ（マウス換算 画素/秒）
ZOOM = 5.                               # トリガーで寄り引きする速さ（ホイール換算 目盛り/秒）

_sdl = None


def target():
    cpu = platform.machine().lower()
    return f"{sys.platform}-{dict(x86_64='amd64', aarch64='arm64').get(cpu, cpu)}"


def library():
    """HALO_SDL、bin/sdl、端末に入っている物、の順に探す。"""
    if os.environ.get("HALO_SDL"):
        return os.environ["HALO_SDL"]
    path = ROOT / "bin/sdl" / target() / FILES.get(sys.platform, "libSDL3.so.0")
    places = [path] + [Path(p) / "libSDL3.dylib" for p in ("/opt/homebrew/lib", "/usr/local/lib") if sys.platform == "darwin"]
    return next((str(p) for p in places if p.is_file()), None) or ctypes.util.find_library("SDL3")


def sdl():
    """SDL3を開き、使う関数だけ型を付ける。"""
    global _sdl
    if _sdl is not None:
        return _sdl
    path = library()
    if not path:
        how = {"darwin": "brew install sdl3", "win32": "python engine/setup_sdl.py"}.get(
            sys.platform, "環境変数 HALO_SDL にライブラリの場所を指定してください")
        raise RuntimeError(f"SDL3 がありません。{how}")
    d = ct.CDLL(path)
    P, I, S, F, B, U = ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_float, ct.c_bool, ct.c_uint32
    for name, result, args in (
            ("GetVersion", I, ()), ("GetError", S, ()), ("SetHint", B, (S, S)), ("InitSubSystem", B, (U,)), ("QuitSubSystem", None, (U,)),
            ("PollEvent", B, (P,)), ("PushEvent", B, (P,)), ("CreateWindow", P, (S, I, I, ct.c_uint64)), ("DestroyWindow", None, (P,)),
            ("SetWindowTitle", B, (P, S)), ("GetWindowFlags", ct.c_uint64, (P,)), ("GetWindowID", U, (P,)),
            ("GetWindowSizeInPixels", B, (P, P, P)), ("SetWindowSize", B, (P, I, I)), ("SetWindowPosition", B, (P, I, I)),
            ("GetWindowPixelDensity", F, (P,)), ("GetWindowDisplayScale", F, (P,)), ("SetWindowFullscreen", B, (P, B)), ("SyncWindow", B, (P,)),
            ("ShowWindow", B, (P,)), ("MinimizeWindow", B, (P,)), ("RestoreWindow", B, (P,)), ("GetCurrentVideoDriver", S, ()),
            ("CreateRenderer", P, (P, S)), ("DestroyRenderer", None, (P,)), ("SetRenderVSync", B, (P, I)), ("GetRendererName", S, (P,)),
            ("CreateTexture", P, (P, U, I, I, I)), ("DestroyTexture", None, (P,)), ("UpdateTexture", B, (P, P, P, I)),
            ("RenderTexture", B, (P, P, P, P)), ("RenderClear", B, (P,)), ("RenderPresent", B, (P,)),
            ("OpenGamepad", P, (U,)), ("CloseGamepad", None, (P,)), ("GetGamepadAxis", ct.c_int16, (P, I)), ("GetGamepadButton", B, (P, I)), ("GetGamepadName", S, (P,)),
            ("StartTextInput", B, (P,)), ("StopTextInput", B, (P,)), ("SetTextInputArea", B, (P, P, I))):
        f = getattr(d, "SDL_" + name)
        f.restype, f.argtypes = result, args
    v = d.SDL_GetVersion()
    found = v // 1000000, v // 1000 % 1000, v % 1000
    if found < VERSION:
        raise RuntimeError(f"SDL3 が古い版です（{'.'.join(map(str, found))}）。{'.'.join(map(str, VERSION))} 以上が必要です")
    d.found = ".".join(map(str, found))
    _sdl = d
    return d


def video_session_available(*, sdl=True):
    """Macの画面に接続できるか。SDLの仮想画面はTkには使えない。"""
    if sys.platform != "darwin":
        return True
    drivers = os.environ.get("SDL_VIDEO_DRIVER", "").strip().lower()
    if sdl and drivers and not any(d.strip() == "cocoa" for d in drivers.split(",")):
        return True
    from .core.mac_tk import desktop_available
    return desktop_available()


def check_video_session():
    """画面につながらないMacでSDLのCocoa初期化を呼ぶと、エラーを返す前にabortする。"""
    if not video_session_available():
        raise RuntimeError("macOSの画面に接続できません。Macのデスクトップにログインし、そこから起動してください。")


def _activate():
    """macOS で、このアプリを前に出す。SDL_RaiseWindow だけでは、ほかのアプリが前にあると効かない（26.3 で確認）"""
    o = ct.CDLL("/usr/lib/libobjc.A.dylib")
    o.objc_getClass.restype = o.sel_registerName.restype = ct.c_void_p
    o.objc_getClass.argtypes = o.sel_registerName.argtypes = [ct.c_char_p]
    send = ("objc_msgSend", o)
    me = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p)(send)(o.objc_getClass(b"NSRunningApplication"), o.sel_registerName(b"currentApplication"))
    return bool(me) and ct.CFUNCTYPE(ct.c_bool, ct.c_void_p, ct.c_void_p, ct.c_ulong)(send)(me, o.sel_registerName(b"activateWithOptions:"), 3)        # 1 だけだと、動いている途中では断られる


class Sdl:
    kind, over, direct = "sdl", None, False

    def __init__(s, gpu=None):
        """gpu：SDL_GPU の描画（halo/core/gpu.py）。渡すと、絵をCPUへ戻さずに窓へ出す"""
        s.d = sdl()
        s.h = s.r = s.t = None
        s.started, s.pads = 0, {}
        s.gpu = gpu if hasattr(gpu, "hg_show") else None
        if s.gpu:
            s.gpu.hg_claim.argtypes = s.gpu.hg_show.argtypes = [ct.c_void_p, ct.c_int]
            s.gpu.hd_set.argtypes = [ct.c_int, ct.c_int, ct.c_void_p]

    def _check(s, ok, what):
        if not ok:
            raise RuntimeError(f"{what}（SDL: {s.d.SDL_GetError().decode('utf8', 'replace')}）")
        return ok

    def open(s, w, h, title, show=1):
        """show：0 は隠したまま、2 は前に出すが操作の対象にしない"""
        check_video_session()
        s.close()
        d = s.d
        d.SDL_SetHint(b"SDL_WINDOW_ACTIVATE_WHEN_SHOWN", b"0" if show == 2 else b"1")
        s._check(d.SDL_InitSubSystem(VIDEO), "画面を使えません")
        s.started = VIDEO
        try:
            return s._create(w, h, title, show)
        except BaseException:
            s.close()
            raise

    def _create(s, w, h, title, show):
        d = s.d
        if d.SDL_InitSubSystem(GAMEPAD):    # コントローラーが使えない環境でも、窓は開く
            s.started |= GAMEPAD
        # macOS のRetina画面は、細かい画素で開くと窓が縦横半分に見え、全画面は約6倍の画素を描くことになる。画面の大きさで開き、拡大はOSに任せる
        flags = RESIZABLE | (0 if sys.platform == "darwin" else DENSE) | HIDDEN
        s.h = d.SDL_CreateWindow(title.encode(), w, h, flags | VULKAN) if s.gpu else None
        s.direct = bool(s.h and s.gpu.hg_claim(s.h, 1))
        if not s.direct:                    # つなげない端末では、絵を一度CPUへ戻して出す
            if s.h:
                d.SDL_DestroyWindow(s.h)
                s.h = None
            s.h = s._check(d.SDL_CreateWindow(title.encode(), w, h, flags), "窓を作れません")
        s.id, s.size, s.t = d.SDL_GetWindowID(s.h), None, None
        s.keys, s.hit, s.move, s.turned, s.buttons = {}, set(), [0., 0.], 0., [0, 0]
        s.at, s.closed, s.focused, s.pad_down = None, 0, 0, set()
        s.suspended = False  # 隠した窓への試験入力もある。明示的にフォーカスを失った後だけ止める。
        s.typing, s.typed, s.editing, s.clock = False, "", "", None
        s.lost = s.entered = s.raised = -9.
        s.size = s._check(s._resize(w, h), "窓の画素数を設定できません")
        s.r = None if s.direct else s._check(d.SDL_CreateRenderer(s.h, None), "画面へ描けません")
        s.synced = None
        if show:
            s._check(d.SDL_ShowWindow(s.h), "窓を表示できません")
        return True

    def close(s):
        d = s.d
        if not s.started:
            return
        for p in s.pads.values():
            d.SDL_CloseGamepad(p)
        s.pads = {}
        if s.t:
            d.SDL_DestroyTexture(s.t)
        if s.r:
            d.SDL_DestroyRenderer(s.r)
        if s.direct:
            s.gpu.hg_claim(s.h, 0)
        if s.h:
            d.SDL_DestroyWindow(s.h)
        d.SDL_QuitSubSystem(s.started)
        s.started, s.direct = 0, False
        s.h = s.r = s.t = None

    def _pixels(s):
        w, h = ct.c_int(), ct.c_int()
        if s.d.SDL_GetWindowSizeInPixels(s.h, ct.byref(w), ct.byref(h)) and w.value > 0 and h.value > 0:
            return w.value, h.value
        return None

    def density(s): return s.d.SDL_GetWindowPixelDensity(s.h) or 1.
    def scale(s): return s.d.SDL_GetWindowDisplayScale(s.h) or 1.

    def _resize(s, w, h):
        """大きさはいつも画素で数える。macOSなどは窓の単位が画素と違う。"""
        k = s.density()
        if not s.d.SDL_SetWindowSize(s.h, max(1, round(w / k)), max(1, round(h / k))):
            return None
        return s._pixels() if s.d.SDL_SyncWindow(s.h) else None

    def title(s, text): s.d.SDL_SetWindowTitle(s.h, text.encode())
    def flags(s): return s.d.SDL_GetWindowFlags(s.h)
    def minimized(s): return bool(s.h and s.flags() & MINIMIZED)
    def filled(s): return bool(s.h and s.flags() & FULLSCREEN)      # 緑のボタンや ⌃⌘F など、mode を通さない全画面も含む

    def mode(s, full, w, h):
        """全画面は、今の画面を覆う枠なしの窓。解像度は切り替えない。"""
        if not s.h or w < 64 or h < 64:
            return False
        if not s.d.SDL_SetWindowFullscreen(s.h, bool(full)) or not s.d.SDL_SyncWindow(s.h):
            return False
        size = s._pixels() if full else s._resize(w, h)
        if not size:
            return False
        if not full:
            s.d.SDL_SetWindowPosition(s.h, CENTERED, CENTERED)
        s.size = size
        return True

    # ---- 入力 ----

    def text(s, on, area=None):
        """文字入力を始める・終える。始めている間、ゲームへ渡すのは Enter・Esc・Tab・BackSpace・Fキーの1押しだけ（変換中は渡さない）。
        area：変換候補を出す場所 (x, y, 幅, 高さ) 画素"""
        if on and area:
            k = s.density()
            x, y, w, h = area
            # Retinaでも幅1画素の入力位置を空の矩形にしない。
            rect = Rect(round(x / k), round(y / k), max(1, round(w / k)), max(1, round(h / k)))
            s.d.SDL_SetTextInputArea(s.h, ct.byref(rect), 0)
        s._check((s.d.SDL_StartTextInput if on else s.d.SDL_StopTextInput)(s.h), "文字入力を切り替えられません")
        s.typing, s.editing = bool(on), ""
        s.keys.clear()
        s.hit.clear()

    def _handle(s, e):
        k = e.type
        if k in (PAD_ADDED, PAD_REMOVED):
            n = e.pad.which
            if k == PAD_ADDED and n not in s.pads and (p := s.d.SDL_OpenGamepad(n)):
                s.pads[n] = p
            elif k == PAD_REMOVED and n in s.pads:
                if n == next(iter(s.pads)):
                    s.pad_down = None if len(s.pads) > 1 else set()
                s.d.SDL_CloseGamepad(s.pads.pop(n))
            return
        if k in (PAD_DOWN, PAD_UP):
            # 次の poll までに離した短い押下も残す。押し続けている状態は _pad で実機から取る。
            if (not s.focused or s.typing or s.pad_down is None
                    or e.pad_button.which != next(iter(s.pads), None)):
                return
            v = PAD_KEYS.get(e.pad_button.button)
            if v is not None:
                if k == PAD_UP:
                    s.pad_down.discard(v)
                elif v not in s.pad_down:
                    if v not in s.keys.values():
                        s.hit.add(v)
                    s.pad_down.add(v)
            return
        if k == QUIT:
            s.closed = 1
            return
        if e.w.window != s.id:
            return
        if k == CLOSE:
            s.closed = 1
        elif k == SIZE:
            if e.w.data1 >= 64 and e.w.data2 >= 64:
                s.size = e.w.data1, e.w.data2
        elif k == FILLED:
            s.entered = time.perf_counter()
        elif k == FOCUS_IN:
            s.focused, s.suspended = 1, False
        elif k == FOCUS_OUT:
            # 同じコマの押下・ドラッグも破棄。確定した文字は残し、変換途中の文字だけ消す。
            s.focused, s.suspended, s.lost = 0, True, time.perf_counter()
            s.keys.clear()
            s.hit.clear()
            s.pad_down = None
            s.at, s.buttons, s.move, s.turned = None, [0, 0], [0., 0.], 0.
            s.editing, s.clock = "", None
        elif s.suspended:
            return
        elif k == KEY_DOWN:
            # 長押しは keys で持つ。復帰後や文字入力終了後のリピートで再押下しない。
            if e.key.repeat:
                return
            v = VK.get(e.key.key)
            if sys.platform == "darwin" and e.key.mod & COMMAND:
                # ⌘ を押している間は、離した知らせが届かないことがある。1押しだけを渡し、押し続けには入れない
                v = MAC_F.get(e.key.key)
                if v is not None and not s.editing:
                    s.hit.add(v)
                return
            if v is not None and s.typing:
                # 変換中のキーは日本語入力が使う。変換していないときの操作キーだけ渡す。
                if not s.editing and (v in (8, 9, 13, 27) or 112 <= v <= 123):
                    s.hit.add(v)
            elif v is not None:
                if v not in s.keys.values():
                    s.hit.add(v)
                s.keys[e.key.scancode] = v     # 離したときは、押したときの番号で消す
        elif k == KEY_UP:
            s.keys.pop(e.key.scancode, None)
        elif k == TEXT and s.typing:
            s.typed += (e.text.text or b"").decode("utf8", "replace")
            s.editing = ""
        elif k == EDITING and s.typing:
            s.editing = (e.text.text or b"").decode("utf8", "replace")
        elif k in (PRESS, RELEASE):
            n = {1: 0, 3: 1}.get(e.button.button)
            if n is not None:
                s.buttons[n] = int(k == PRESS)
                s.at = e.button.x, e.button.y
        elif k == MOTION:
            at = e.motion.x, e.motion.y
            if any(s.buttons) and s.at:
                f = s.density()
                s.move[0] += (at[0] - s.at[0]) * f
                s.move[1] += (at[1] - s.at[1]) * f
            s.at = at
        elif k == WHEEL:
            s.turned += e.wheel.y * (-1 if e.wheel.direction == 1 else 1)     # 1 は、上下を入れ替える設定

    def sticks(s):
        """最初のコントローラーの (左x, 左y, 右x, 右y, 左トリガー, 右トリガー)。−1〜1"""
        p = next(iter(s.pads.values()), None)
        if p is None:
            return None
        v = [max(-1., s.d.SDL_GetGamepadAxis(p, k) / 32767) for k in range(6)]
        return [x if abs(x) > REST else 0. for x in v]

    def _pad(s, i, dt):
        if not s.focused:
            return
        a = s.sticks()
        if a is None:
            s.pad_down = set()
            return
        p = next(iter(s.pads.values()))
        down = {v for k, v in PAD_KEYS.items() if s.d.SDL_GetGamepadButton(p, k)}
        for on, c in ((a[1] < -STICK, "W"), (a[1] > STICK, "S"), (a[0] < -STICK, "A"), (a[0] > STICK, "D")):
            if on:
                down.add(ord(c))
        if np.hypot(a[0], a[1]) > HURRY:
            down.add(16)
        if s.typing:
            s.pad_down = down
            return
        for v in down:
            # フォーカスや操作するパッドが戻った直後は押し続けている状態だけを渡す。
            if s.pad_down is not None and v not in s.pad_down and not i.down[v]:
                i.hit[v] = 1
            i.down[v] = 1
        s.pad_down = down
        if (a[2] or a[3]) and not (i.left or i.right):
            i.left = 1
            i.dx, i.dy = a[2] * TURN * dt, a[3] * TURN * dt
        i.wheel += (a[5] - a[4]) * ZOOM * dt

    def _regain(s, now):
        """macOS は、全画面へ移る間に操作の対象を Finder へ渡し、返さないことがある。移る前に対象だった時だけ、窓を前へ出し直す。
        戻した直後にもう一度渡ることもあるので、数秒の間は失うたびに戻す。利用者が後で別のアプリへ移った時は働かない"""
        if now - s.entered < 3 and abs(s.lost - s.entered) < 1.5 and now - s.raised > .3 and not s.flags() & FOCUSED:
            s.raised = now
            _activate()
            s.d.SDL_RaiseWindow(s.h)

    def poll(s, i):
        """前回からの入力を i へ書き、たまった分を消す"""
        e = Event()
        while s.d.SDL_PollEvent(ct.byref(e)):
            s._handle(e)
        now = time.perf_counter()
        if sys.platform == "darwin":
            s._regain(now)
        dt = 0. if s.clock is None else min(now - s.clock, .1)
        s.clock = now
        ct.memset(ct.byref(i), 0, ct.sizeof(i))
        for v in s.keys.values():
            i.down[v] = 1
        for v in s.hit:
            i.hit[v] = 1
        i.dx, i.dy, i.wheel = *s.move, s.turned
        i.left, i.right = s.buttons
        i.w, i.h = s.size
        i.closed, i.focused = s.closed, s.focused
        s.hit, s.move, s.turned = set(), [0., 0.], 0.
        s._pad(i, dt)
        return True

    # ---- 絵 ----

    def show(s, image, vsync=False):
        """(高さ, 幅, 3) uint8 を窓いっぱいに出す"""
        d = s.d
        a = np.ascontiguousarray(image[..., :3], np.uint8)
        h, w = a.shape[:2]
        if s.synced != bool(vsync):
            d.SDL_SetRenderVSync(s.r, int(bool(vsync)))    # 使えない端末では、そのまま出す
            s.synced = bool(vsync)
        if not s.t or s.shape != (w, h):
            # 置き換えに失敗しても、前の解像度での再試行と窓の破棄を安全に行えるようにする。
            texture = s._check(d.SDL_CreateTexture(s.r, RGB24, STREAMING, w, h), "画像を用意できません")
            if s.t:
                d.SDL_DestroyTexture(s.t)
            s.t, s.shape = texture, (w, h)
        return bool(d.SDL_UpdateTexture(s.t, None, a.ctypes.data, w * 3) and d.SDL_RenderClear(s.r)
                    and d.SDL_RenderTexture(s.r, s.t, None, None) and d.SDL_RenderPresent(s.r))

    def overlay(s, image=None):
        """絵の上に重ねる (高さ, 幅, 4) uint8。None で消す"""
        s.over = None if image is None else np.array(image, np.uint8)
        if s.direct:
            s.gpu.hd_set(*((0, 0, None) if image is None else (image.shape[1], image.shape[0], s.over.ctypes.data)))

    def present(s, draw, vsync):
        if s.direct:
            draw(False)
            t = time.perf_counter()
            return bool(s.gpu.hg_show(s.h, int(bool(vsync)))), t
        image = draw(True)
        if s.over is not None and s.over.shape[:2] == image.shape[:2]:
            a = s.over[..., 3:].astype(np.uint16)
            image = ((image[..., :3] * (255 - a) + s.over[..., :3] * a + 127) // 255).astype(np.uint8)
        t = time.perf_counter()
        return s.show(image, vsync), t

    def about(s):
        name = b"gpu" if s.direct else s.d.SDL_GetRendererName(s.r)
        return dict(sdl=s.d.found, system=s.d.SDL_GetCurrentVideoDriver().decode(), renderer=name.decode() if name else None,
                    pixels=s._pixels(), density=s.density(), scale=s.scale(), pads=[(s.d.SDL_GetGamepadName(p) or b"?").decode("utf8", "replace") for p in s.pads.values()])


def choose(kind, d=None):
    if kind not in KINDS:
        raise ValueError(f"窓は {' か '.join(KINDS)} です: {kind}")
    from .core.gpu import wanted
    return Direct3D(d) if kind == "native" and not wanted() else Sdl(d)     # 従来の窓は Windows の Direct3D だけ


# ---- 入力の確認画面 ----

NAMES = {27: "Esc", 13: "Enter", 32: "Space", 16: "Shift", 17: "Ctrl", 18: "Alt", 37: "←", 38: "↑", 39: "→", 40: "↓", 219: "[", 221: "]", 8: "BackSpace", 9: "Tab"}


JA = ("Halo　窓と入力の確認", "画素　表示倍率", "キー", "最後に押したキー", "コントローラー", "つながっていません", "文字", "Tab で文字入力を始める・終える",
      "ドラッグで点が動く。ホイールで大きさ", "F11 全画面　　Esc で閉じる", "　　（窓を押すと操作できます）")
EN = ("Halo window and input check", "px, scale", "Keys", "Last key", "Controller", "not connected", "Text", "Tab: start / stop typing",
      "Drag to move, wheel to resize", "F11 full screen    Esc close", "    (click here to use keys)")


def _fonts():
    """日本語のフォントが無い端末では、英語で表示する"""
    from PIL import ImageFont
    from .film.video import font
    try:
        font(20)
        return font, JA
    except RuntimeError:
        return (lambda n: ImageFont.load_default(n)), EN


def label(v): return NAMES.get(v) or (f"F{v - 111}" if 112 <= v <= 123 else chr(v) if 48 <= v <= 90 else f"No.{v}")


def card(size, i, about, note, dot, sticks, text, fonts={}):
    """今の入力を絵にする"""
    from PIL import Image, ImageDraw
    if "face" not in fonts:
        fonts["face"], fonts["words"] = _fonts()
    font, T = fonts["face"], fonts["words"]
    w, h = size
    k = max(.6, min(w / 960, h / 600))
    f = lambda n: fonts.setdefault(round(n * k), font(round(n * k)))
    im = Image.new("RGB", size, "#101a2c")
    g = ImageDraw.Draw(im)
    p = lambda x, y: (x * k, y * k)
    g.text(p(32, 24), T[0], font=f(30), fill="#f0e6cf")
    g.text(p(32, 68), f"SDL {about['sdl']}   {about['system']}   {about['renderer']}   {w}x{h} {T[1]} {about['scale']:.2f}", font=f(17), fill="#8fa6c4")
    for n, (name, v) in enumerate(((T[2], "  ".join(label(v) for v in range(256) if i.down[v]) or "-"), (T[3], note or "-"),
                                   (T[4], ", ".join(about["pads"]) or T[5]), (T[6], text or T[7]))):
        g.text(p(32, 122 + 62 * n), name, font=f(16), fill="#6f87a8")
        g.text(p(32, 144 + 62 * n), v, font=f(24), fill="#ffffff")
    box = [*p(620, 122), *p(928, 370)]
    g.rounded_rectangle(box, 10 * k, outline="#39537a", width=2)
    g.text(p(632, 130), T[8], font=f(14), fill="#6f87a8")
    x, y, r = 774 + dot[0], 250 + dot[1], dot[2]
    g.ellipse([*p(x - r, y - r), *p(x + r, y + r)], fill="#f0b35a" if i.left else "#5ac8f0" if i.right else "#ffffff")
    if sticks:
        for n in (0, 1):
            cx, cy = 690 + 170 * n, 450
            g.ellipse([*p(cx - 46, cy - 46), *p(cx + 46, cy + 46)], outline="#39537a", width=2)
            q, u = cx + 46 * sticks[2 * n], cy + 46 * sticks[2 * n + 1]
            g.ellipse([*p(q - 9, u - 9), *p(q + 9, u + 9)], fill="#f0b35a")
    g.text(p(32, 548), T[9] + ("" if i.focused else T[10]), font=f(17), fill="#8fa6c4")
    return np.asarray(im)


def check(seconds=None, shot=None, size=(960, 600)):
    """入力の確認画面。seconds で自動で閉じ、shot に最後の絵を保存する"""
    s, i = Sdl(), Input()
    s.open(*size, "Halo")
    note, dot, frames, full, start, about = "", [0., 0., 14.], 0, False, time.perf_counter(), s.about()
    try:
        while True:
            s.poll(i)
            if i.closed or i.hit[27]:
                break
            if s.minimized():
                time.sleep(.03)
                continue
            if i.hit[122]:
                full = not full
                s.mode(full, *size)
            if i.hit[8]:
                s.typed = s.typed[:-1]
            if i.hit[9]:
                s.text(not s.typing, (32, 330, 400, 40))
                s.typed = ""
            hits = [v for v in range(256) if i.hit[v]]
            if hits:
                note = label(hits[-1])
            k = max(.6, min(i.w / 960, i.h / 600))
            dot = [float(np.clip(dot[0] + i.dx / k, -140, 140)), float(np.clip(dot[1] + i.dy / k, -80, 100)), float(np.clip(dot[2] + 2 * i.wheel, 5, 40))]
            if frames % 30 == 0:
                about = s.about()
            text = (s.typed + s.editing + "▏") if s.typing else ""
            image = card((max(i.w, 64), max(i.h, 64)), i, about, note, dot, s.sticks(), text)
            if not s.show(image, True):
                raise RuntimeError("絵を出せません: " + s.d.SDL_GetError().decode("utf8", "replace"))
            frames += 1
            if seconds and time.perf_counter() - start > seconds:
                break
            time.sleep(.002)
        about = s.about()
    finally:
        s.close()
    if shot and frames:
        from PIL import Image
        Path(shot).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(shot)
    return dict(frames=frames, seconds=round(time.perf_counter() - start, 2), **about, shot=str(shot) if shot else None)
