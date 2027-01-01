# Copyright (c) 2026 Lida
"""作品を一度動かし、開いたファイルを全部記録する（GB01）。Python側は監査の仕組みで、描画DLLの側は CreateFileW の差し替えで拾う。
人物の組み立てと、歩き・走り・跳びの重い計算はここで済ませ、結果を残す。画面は出さない。別の処理として呼ぶ：

    python -m halo.package.rehearse <project.json> <結果のフォルダ> <コマ数> [素体が書かれていない時の素体]

人物を組み立てる間だけに開いた物（figure）と、ほかの時に開いた物（opened）を分ける。アプリには組み立て終えた人物を入れるので、figure の側は要らない。
"""
import ctypes as ct
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import pickle
import sys
import zlib

OPENED, FIGURE, DLLS, KEEP = set(), set(), set(), []
MAKING = [False]


def _note(path):
    (FIGURE if MAKING[0] else OPENED).add(os.path.abspath(path))


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode, flags = args[1], args[2] if len(args) > 2 else 0
        if not (isinstance(mode, str) and set(mode) & set("wax+")) and not (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR)):
            _note(os.fsdecode(args[0]))
    elif event == "ctypes.dlopen" and args and args[0]:
        DLLS.add(str(args[0]))


def watch(dll):
    """dll が kernel32 の CreateFileW を呼ぶ所を差し替えて、開いた名前を記録する（この処理の中だけ）"""
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.VirtualProtect.argtypes = [ct.c_void_p, ct.c_size_t, w.DWORD, ct.POINTER(w.DWORD)]
    base = dll._handle
    at = lambda off, kind: kind.from_address(base + off)
    pe = at(0x3c, ct.c_uint32).value
    if at(pe, ct.c_uint32).value != 0x4550 or at(pe + 24, ct.c_uint16).value != 0x20b:
        raise RuntimeError("描画DLLの形式が違います")
    q = at(pe + 24 + 112 + 8, ct.c_uint32).value        # 取り込み表
    kind = ct.WINFUNCTYPE(ct.c_void_p, ct.c_wchar_p, w.DWORD, w.DWORD, ct.c_void_p, w.DWORD, w.DWORD, ct.c_void_p)
    while at(q + 12, ct.c_uint32).value:
        names, slots, i = at(q, ct.c_uint32).value or at(q + 16, ct.c_uint32).value, at(q + 16, ct.c_uint32).value, 0
        while at(names + 8 * i, ct.c_uint64).value:
            v = at(names + 8 * i, ct.c_uint64).value
            if not v >> 63 and ct.string_at(base + v + 2) == b"CreateFileW":
                slot = at(slots + 8 * i, ct.c_uint64)
                real = kind(slot.value)
                def opened(name, access, *rest):
                    if name and not access & 0x40000000:
                        OPENED.add(os.path.abspath(name))       # 描画DLLの分は、いつ開いてもアプリに要る
                    return real(name, access, *rest)
                mine, old = kind(opened), w.DWORD()
                KEEP.append((real, mine))
                if not k.VirtualProtect(ct.addressof(slot), 8, 4, ct.byref(old)):
                    raise ct.WinError(ct.get_last_error())
                slot.value = ct.cast(mine, ct.c_void_p).value
                k.VirtualProtect(ct.addressof(slot), 8, old.value, ct.byref(old))
                return True
            i += 1
        q += 20
    return False


def main(project, out, frames, base=None):
    sys.addaudithook(_audit)
    from dataclasses import replace
    from ..core import geom
    if not watch(geom.dll()):                           # 開発版でなく、配る方の描画DLLを使う
        raise RuntimeError("描画DLLが開くファイルを記録できません")
    from .. import graphics, play, stage
    from .figure import Keep
    if base:
        from .. import spec
        spec.default_base = lambda: base
    class Marked(Keep):
        def load(self, folder):
            MAKING[0] = True
        def save(self, folder, made):
            super().save(folder, made)
            MAKING[0] = False
    stage.KEEP = Marked()
    from ..core.render import Renderer
    ready = Renderer.__init__
    def drawing(self, *a, **k):                         # 描画の準備は人物の組み立ての途中で始まるが、アプリでも通る
        was, MAKING[0] = MAKING[0], False
        try:
            ready(self, *a, **k)
        finally:
            MAKING[0] = was
    Renderer.__init__ = drawing
    seen = {}
    def script(k, i, g):
        if k == 0:
            seen["clips"] = pickle.dumps(g.clips.state(), 5)
            seen["sway"] = zlib.compress(pickle.dumps(g.hang.baked_state(), 5), 1) if g.hang is not None else b""
            seen["bank"] = zlib.compress(pickle.dumps(g.bank.state(), 5), 1)
        # 画質を変えた時に使うシェーダーも、同じ場で通しておく
        if k % 12 == 0:
            level = graphics.LEVELS[(k // 12) % 3]
            g.display = replace(g.display, quality=level)
        if k == frames - 24:
            g.look["preset"] = "real" if g.look["preset"] == "toon" else "toon"
        if k == frames - 12:
            g.look["preset"] = "toon" if g.look["preset"] == "real" else "real"
        i.down[ord("W")] = k % 60 < 45
        i.down[16] = 60 <= k % 180 < 100
        if k % 50 == 30:
            i.hit[32] = 1
        return k < frames
    r = play.run(project, show=False, script=script)
    out = Path(out)
    (out / "clips.pkl").write_bytes(seen["clips"])
    (out / "sway.bin").write_bytes(seen["sway"])
    (out / "bank.bin").write_bytes(seen["bank"])
    (out / "figure.bin").write_bytes(stage.KEEP.made[Path(project).resolve().parent])
    (out / "trace.json").write_text(json.dumps(dict(opened=sorted(OPENED), figure=sorted(FIGURE - OPENED), dlls=sorted(DLLS), modules={n: getattr(m, "__file__", None) for n, m in sorted(sys.modules.items())}, run=r), ensure_ascii=False, default=str), "utf8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
