# Copyright (c) 2026 Lida
"""macOS の画面の接続確認と、Tk のボタン・マウス・トラックパッド・キー。

macOS の tk.Button は OS の部品で、背景の色の指定を無視して白く描く。濃い背景に白い文字の画面では、文字が消える。
同じ指定で動くボタンを、色の付く Label で作る。ほかのOSでは何も替えない。
右ボタンの番号も macOS だけ違うので、right() と camera() で受ける。
トラックパッドの2本指は、Tk 9 では <MouseWheel> でなく <TouchpadScroll> で届くので、wheel() で受ける。
近道のキーは control でなく command（⌘）なので、held() と shortcut() で見る。
"""
from functools import lru_cache
import sys


def desktop_available():
    """Macで実際の画面に接続できるか。制作机の単体版でもSDLなしで使う。"""
    if sys.platform != "darwin":
        return True
    import ctypes as ct
    cg = ct.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    current = cg.CGSessionCopyCurrentDictionary
    current.argtypes, current.restype = [], ct.c_void_p
    release = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation").CFRelease
    release.argtypes, release.restype = [ct.c_void_p], None
    session = current()
    if not session:
        return False
    release(session)
    return True


def right(widget, press, drag=None):
    """右クリックと、押したままの移動を受ける。macOS の右ボタンは Tk 8.6 では2番、9.0 では3番。control を押したクリックも同じに扱う"""
    if widget.tk.call("tk", "windowingsystem") != "aqua":
        widget.bind("<Button-3>", press)
        if drag: widget.bind("<B3-Motion>", drag)
        return
    for e in ("<Button-2>", "<Button-3>", "<Control-Button-1>", "<Control-Double-Button-1>"):      # 続けて押しても、左の2度押しにしない
        widget.bind(e, press)
    for e in ("<B2-Motion>", "<B3-Motion>", "<Control-B1-Motion>", "<Control-ButtonRelease-1>"):
        widget.bind(e, drag if drag and "Motion" in e else lambda e: None)      # 空でも受けて、左の操作にしない


def aqua(widget):
    return widget.tk.call("tk", "windowingsystem") == "aqua"


def camera(widget, press, drag, release=None):
    """視点の操作。press に渡す e.num は、回すとき 3・ずらすとき 2。macOS では control を押したドラッグも「回す」、shift を足すと「ずらす」"""
    def start(n):
        def f(e):
            e.num = n
            return press(e)
        return f
    mac = aqua(widget)
    turn = 2 if mac and int(widget.tk.call("info", "tclversion").split(".")[0]) < 9 else 3
    ways = [(f"Button-{turn}", f"B{turn}-Motion", f"ButtonRelease-{turn}", 3), (f"Button-{5-turn}", f"B{5-turn}-Motion", f"ButtonRelease-{5-turn}", 2)]
    if mac:
        ways += [(f"Shift-Button-{turn}", f"Shift-B{turn}-Motion", f"Shift-ButtonRelease-{turn}", 2),
                 ("Control-Button-1", "Control-B1-Motion", "Control-ButtonRelease-1", 3),
                 ("Control-Shift-Button-1", "Control-Shift-B1-Motion", "Control-Shift-ButtonRelease-1", 2)]
    for down, move, up, n in ways:
        widget.bind(f"<{down}>", start(n))
        widget.bind(f"<{move}>", drag)
        if release or "-1" in up: widget.bind(f"<{up}>", release or (lambda e: None))      # 空でも受けて、左の操作にしない


def wheel(widget, turned, step=False, everywhere=False):
    """ホイールとトラックパッドの2本指。turned に渡す e.delta は、どのOSでもホイール1目盛りが 120（奥へ回すと正）。
    step は、1目盛り分たまるごとに1回呼ぶ（行送り用）。everywhere は、画面のどこで回しても呼ぶ"""
    mac, bind, rest = aqua(widget), widget.bind_all if everywhere else widget.bind, [0.]

    def send(e, d):
        if step:
            rest[0] = d if rest[0] * d < 0 else rest[0] + d
            if abs(rest[0]) < 120: return None
            d = 120 if rest[0] > 0 else -120
            rest[0] = 0.
        e.delta = d
        return turned(e)

    def pad(e):
        dy = int(widget.tk.call("tk::PreciseScrollDeltas", e.delta)[1])      # 画素。横だけの動きは使わない
        return send(e, dy * 2.) if dy else None
    old = mac and int(widget.tk.call("info", "tclversion").split(".")[0]) < 9
    bind("<MouseWheel>", lambda e: send(e, e.delta * (40. if old else 1.)), add="+" if everywhere else None)      # 8.6 の macOS は、1行が 1
    if widget.tk.call("tk", "windowingsystem") == "x11":
        for n, d in ((4, 120.), (5, -120.)): bind(f"<Button-{n}>", lambda e, d=d: send(e, d), add="+" if everywhere else None)
    if mac and not old: bind("<TouchpadScroll>", pad, add="+" if everywhere else None)


def still(widget):
    """欄の上で回しても、値を変えない"""
    widget.bind("<MouseWheel>", lambda e: "break")
    if aqua(widget) and int(widget.tk.call("info", "tclversion").split(".")[0]) >= 9: widget.bind("<TouchpadScroll>", lambda e: "break")


def held(e):
    """近道のキー（control、macOS では command も）が押されているか"""
    return bool(e.state & 4 or e.state & 8 and aqua(e.widget))      # Windows の 8 は NumLock


def shortcut(widget, key, run):
    """control＋key。macOS では command＋key も"""
    for k in ("Control", "Command") if aqua(widget) else ("Control",): widget.bind(f"<{k}-{key}>", run)


def closing(root, close):
    """窓を閉じるときに close を呼ぶ。macOS の ⌘Q は窓を閉じる知らせを出さずに終わるので、同じ道へ通す（保存の確認が抜ける）"""
    root.protocol("WM_DELETE_WINDOW", close)
    if aqua(root): root.createcommand("tk::mac::Quit", close)


def words(widget, text):
    """操作の説明。中ボタンの無い macOS では、代わりの操作を書く"""
    return text.replace("中ドラッグ", "shift＋右ドラッグ") if aqua(widget) else text


@lru_cache
def button(tk):
    """画面で使うボタンの型。macOS 以外は tk.Button そのもの"""
    if sys.platform != "darwin":
        return tk.Button

    class Button(tk.Label):
        """tk.Button と同じ書き方で使う。command・state・invoke と、Space での操作に対応する"""
        OWN = ("command", "activebackground", "activeforeground", "overrelief", "default", "repeatdelay", "repeatinterval")

        def __init__(s, parent=None, cnf={}, **k):
            s.own, s.inside, s.held = {}, False, False
            k = {**cnf, **k}
            super().__init__(parent, **{"padx": 8, "pady": 3, "takefocus": 1, "highlightthickness": 1, "disabledforeground": "#7f8b92"})
            s.configure(**k)
            quiet = s.cget("bg")
            super().configure(highlightbackground=k.get("highlightbackground", quiet), highlightcolor=k.get("highlightcolor", s.cget("fg")))
            for name, f in (("<Enter>", lambda e: s._over(True)), ("<Leave>", lambda e: s._over(False)), ("<ButtonPress-1>", lambda e: s._hold(True)),
                            ("<ButtonRelease-1>", s._release), ("<space>", lambda e: s.invoke())):
                s.bind(name, f)

        def configure(s, cnf=None, **k):
            if isinstance(cnf, str) or cnf is None and not k:
                return (cnf, cnf, cnf, "", s.own.get(cnf)) if cnf in s.OWN else super().configure(cnf)
            k = {**(cnf or {}), **k}
            for name in s.OWN:
                if name in k: s.own[name] = k.pop(name)
            for short, name in (("background", "bg"), ("foreground", "fg")):
                if short in k: k[name] = k.pop(short)
            s.own.update({name: k.pop(name) for name in ("bg", "fg") if name in k})
            if k: super().configure(**k)
            s._paint()
        config = configure

        def cget(s, name):
            name = {"background": "bg", "foreground": "fg"}.get(name, name)
            return s.own[name] if name in s.own else super().cget(name)
        __getitem__ = cget

        def __setitem__(s, name, value): s.configure(**{name: value})

        def _paint(s):
            """押せる間、指している時だけ active の色にする"""
            on = s.inside and str(super().cget("state")) != "disabled"
            for name, active in (("bg", "activebackground"), ("fg", "activeforeground")):
                v = s.own.get(active) if on else None
                v = v or s.own.get(name)
                if v: super().configure(**{name: v})

        def _over(s, inside): s.inside = inside; s._paint()

        def _hold(s, held): s.held = held

        def _release(s, e):
            """押したまま外で離したら、何もしない"""
            held, s.held = s.held, False
            if held and 0 <= e.x < s.winfo_width() and 0 <= e.y < s.winfo_height(): s.invoke()

        def invoke(s):
            f = s.own.get("command")
            if str(super().cget("state")) != "disabled" and f: return f() if callable(f) else s.tk.call(f)

        def flash(s): pass
    return Button


def before_sdl():
    """SDL より先に、アプリの本体を Tk の物にする。macOS だけ。

    アプリの本体（NSApp）は、先に使った側が作る1つだけ。SDL の物になった後で Tk の窓を開くと、プログラムごと落ちる。
    Tk を読み込んでいないプログラム（SDL の窓だけの操作画面など）では何もしない。"""
    if sys.platform != "darwin" or "tkinter" not in sys.modules or not desktop_available():
        return False
    import _tkinter      # Tk の部品を開いて、下の型を使えるようにする
    import ctypes as ct
    o = ct.CDLL("/usr/lib/libobjc.A.dylib")
    for f in (o.objc_getClass, o.sel_registerName):
        f.argtypes, f.restype = [ct.c_char_p], ct.c_void_p
    app = o.objc_getClass(b"TKApplication")
    if not app:
        return False
    send = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p)(("objc_msgSend", o))
    return bool(send(app, o.sel_registerName(b"sharedApplication")))
