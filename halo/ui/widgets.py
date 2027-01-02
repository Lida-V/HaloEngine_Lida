# Copyright (c) 2026 Lida
"""HALO CELESTIAL OBSIDIAN — Pillow 2×SS カスタム描画UI部品群。

直角・フラットな標準 Tkinter 部品から脱却し、
  - 45°精密面取り（チャンファー）
  - 上部 1px プラチナ白銀スペキュラリム光
  - 微細縦グラデーションの金属/黒曜石ボディ
  - 蒼晶ダイヤモンド（◆）シグネチャ
  - 精密ベクターラインアイコン
を備えた専用部品を、既存テスト・Tk互換APIを保ったまま提供する。
"""
import tkinter as tk
from tkinter import font as tkfont
import weakref

from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import theme as T
from .icons import render_icon

# Tkルートごとの PhotoImage キャッシュ（異なる tk.Tk() 間での混線防止）
_ROOT_CACHE = weakref.WeakKeyDictionary()
_PIL_FONT_CACHE = {}


def _cache_for(widget):
    root = widget.winfo_toplevel()
    # Toplevel が複数ある場合は最上位 Tk を引く
    try:
        tk_root = root.nametowidget(".")
    except Exception:
        tk_root = root
    c = _ROOT_CACHE.get(tk_root)
    if c is None:
        c = {}
        _ROOT_CACHE[tk_root] = c
    return c


def _rgba(hex_color, a=255):
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def _pil_font(size_pt=9, bold=False):
    """OSに応じた読みやすい日本語/中国語/英数TrueTypeフォントを取得。"""
    try:
        from .. import i18n as _i18n
        is_zh = _i18n.get_lang() == "zh"
    except Exception:
        is_zh = False
    key = (is_zh, size_pt, bold)
    if key in _PIL_FONT_CACHE:
        return _PIL_FONT_CACHE[key]
    px = max(10, int(round(size_pt * 1.333)))
    if is_zh:
        candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc" if bold else "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Bold.otf" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSansSC-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\YuGothB.ttc" if bold else r"C:\Windows\Fonts\YuGothM.ttc",
            r"C:\Windows\Fonts\YuGothR.ttc",
            r"C:\Windows\Fonts\meiryob.ttc" if bold else r"C:\Windows\Fonts\meiryo.ttc",
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            # 名前の似た Hiragino Sans GB は中国語用で、「−」が無く、漢字の形も違う
            "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc" if bold else "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    loaded = None
    for path in candidates:
        try:
            loaded = ImageFont.truetype(path, px)
            break
        except Exception:
            continue
    if loaded is None:
        loaded = ImageFont.load_default()
    _PIL_FONT_CACHE[key] = loaded
    return loaded


def _chamfer_pts(x0, y0, x1, y1, c):
    return [
        (x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c),
        (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c),
    ]


def _variant_spec(variant, hover, pressed, disabled):
    """(top_rgb, bot_rgb, border_hex, specular_hex, text_hex, icon_hex, glow_hex)"""
    if disabled:
        return ("#151820", "#12151C", "#232733", "#232733", T.INK_MUTED, T.INK_MUTED, None)
    if variant in ("primary", "active", "gold"):
        if pressed:
            return ("#BA9249", "#8E6E34", "#F2CE88", "#F2CE88", "#0B0C10", "#0B0C10", "#E2B86B")
        if hover:
            return ("#F6D89B", "#D9AC5B", "#FFF0C8", "#FFF5DC", "#0B0C10", "#0B0C10", "#F2CE88")
        return ("#EBC67D", "#C89B4D", "#F2CE88", "#FFF0C8", "#0B0C10", "#0B0C10", "#E2B86B")
    if variant == "crystal":
        if pressed:
            return ("#1A273D", "#121B2B", T.CRYSTAL, T.CRYSTAL_BRIGHT, T.CRYSTAL_BRIGHT, T.CRYSTAL_BRIGHT, T.CRYSTAL)
        if hover:
            return ("#243656", "#182438", T.CRYSTAL_BRIGHT, T.CRYSTAL_BRIGHT, "#FFFFFF", T.CRYSTAL_BRIGHT, T.CRYSTAL)
        return ("#1B2840", "#131C2D", T.CRYSTAL_DEEP, T.CRYSTAL, T.CRYSTAL_BRIGHT, T.CRYSTAL, T.CRYSTAL_DEEP)
    if variant == "warn":
        if hover:
            return ("#F0AA68", "#C87D36", "#FFD1A0", "#FFE5C7", "#0D0E12", "#0D0E12", T.WARN)
        return ("#E59A54", "#B8722E", "#F5B87A", "#FFD9B0", "#0D0E12", "#0D0E12", T.WARN)
    if variant == "segment":
        if pressed:
            return ("#13161E", "#101218", T.CRYSTAL_DEEP, T.BORDER_HI, T.INK, T.CRYSTAL, None)
        if hover:
            return ("#262B38", "#1E222E", T.BORDER_HI, "#4A546A", "#FFFFFF", T.CRYSTAL_BRIGHT, None)
        return ("#191D26", "#141720", "#222633", "#2A3040", T.INK_DIM, T.INK_DIM, None)
    # normal
    if pressed:
        return ("#161922", "#12151C", T.HALO_DEEP, T.BORDER_HI, T.INK, T.HALO, None)
    if hover:
        return ("#282D3B", "#1F2430", T.CRYSTAL_DEEP, "#5C6C8A", "#FFFFFF", T.CRYSTAL_BRIGHT, None)
    return ("#222633", "#181B24", "#2E3444", "#3E465B", T.INK, T.INK_DIM, None)


def _render_button_pil(w, h, text, icon, variant, hover, pressed, disabled,
                       parent_bg, chamfer=4, bold=False, font_size=9):
    S = 2  # 2x supersample
    W, H = max(2, int(w)) * S, max(2, int(h)) * S
    top_c, bot_c, border_c, spec_c, txt_c, ic_c, _ = _variant_spec(variant, hover, pressed, disabled)
    im = Image.new("RGBA", (W, H), _rgba(parent_bg))
    c = chamfer * S
    poly = _chamfer_pts(S, S, W - S - 1, H - S - 1, c)

    # 縦グラデーション面をマスク描画
    grad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    tr, tg, tb, _ = _rgba(top_c)
    br, bg_, bb, _ = _rgba(bot_c)
    for y in range(H):
        t = y / max(1, H - 1)
        r = int(tr + (br - tr) * t)
        g = int(tg + (bg_ - tg) * t)
        b = int(tb + (bb - tb) * t)
        gd.line([(0, y), (W, y)], fill=(r, g, b, 255))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    im.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(im)
    # 枠線
    d.polygon(poly, outline=_rgba(border_c), width=S)
    # 上部 1px プラチナ/ゴールド スペキュラリム光
    d.line([(S + c, S + 1), (W - S - 1 - c, S + 1)], fill=_rgba(spec_c, 190 if not disabled else 70), width=max(1, S // 2))
    # primary/active時は左端に極細ハイライト切込み
    if variant in ("primary", "active", "gold") and not disabled:
        d.line([(S + c + 4, H - S - 2), (W - S - 1 - c - 4, H - S - 2)], fill=_rgba("#6A4E1F", 150), width=max(1, S // 2))

    # アイコン + テキスト中央配置
    f = _pil_font(font_size, bold or variant in ("primary", "active", "gold"))
    # 2xフォントを1xよりシャープに描くため、2x用に別途取得
    f2 = _pil_font(font_size * 2, bold or variant in ("primary", "active", "gold"))
    bbox = d.textbbox((0, 0), text, font=f2) if text else (0, 0, 0, 0)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    ic_img = None
    ic_sz = 14 * S
    gap = (5 * S) if (icon and text) else 0
    if icon:
        ic_img = render_icon(icon, ic_sz, ic_c)
    total_w = (ic_sz if ic_img else 0) + gap + tw
    sx = (W - total_w) // 2
    if ic_img is not None:
        im.alpha_composite(ic_img, (int(sx), int((H - ic_sz) // 2)))
        sx += ic_sz + gap
    if text:
        ty = (H - th) // 2 - bbox[1]
        d.text((sx - bbox[0], ty), text, font=f2, fill=_rgba(txt_c))

    return im.resize((max(2, int(w)), max(2, int(h))), Image.LANCZOS)


def _bg_to_variant(bg_val):
    """既存コードからの configure(bg=...) を造形バリアントへ自動変換。"""
    if not bg_val:
        return None
    v = str(bg_val).upper()
    if v in (T.HALO.upper(), T.HALO_BRIGHT.upper(), T.HALO_DEEP.upper(), "#117969", "#126C75", "#086966"):
        return "active"
    if v in (T.WARN.upper(), "#9A6A1C"):
        return "warn"
    if v in (T.CRYSTAL.upper(), T.CRYSTAL_DEEP.upper(), T.CRYSTAL_TINT.upper()):
        return "crystal"
    return "normal"


class HaloButton(tk.Label):
    """45°面取り＋上部リム光＋精密アイコンを備えたカスタムボタン（tk.Button 互換）。"""
    _OWN = (
        "command", "variant", "icon", "chamfer", "bold", "font_size",
        "activebackground", "activeforeground", "overrelief", "default",
        "repeatdelay", "repeatinterval", "disabledforeground",
        "padx", "pady", "bg", "background", "fg", "foreground",
        "relief", "bd", "borderwidth", "highlightthickness", "highlightbackground",
        "highlightcolor", "width", "text", "state",
    )

    def __init__(self, parent, text="", command=None, variant="normal", icon=None,
                 chamfer=4, bold=False, font_size=9, padx=11, pady=5,
                 width=None, state="normal", **kw):
        parent_bg = kw.pop("parent_bg", None)
        if parent_bg is None:
            try:
                parent_bg = parent.cget("bg")
            except Exception:
                parent_bg = T.BG
        if kw.get("primary") or kw.get("active"):
            variant = "primary" if kw.get("primary") else "active"
        kw.pop("primary", None)
        kw.pop("active", None)
        if "bg" in kw or "background" in kw:
            mapped = _bg_to_variant(kw.get("bg", kw.get("background")))
            if mapped and variant == "normal":
                variant = mapped
        self._own = {
            "text": text, "command": command, "variant": variant, "icon": icon,
            "chamfer": chamfer, "bold": bold, "font_size": font_size,
            "padx": padx, "pady": pady, "width": width, "state": state,
            "bg": T.HALO if variant in ("primary", "active", "gold") else (T.WARN if variant == "warn" else T.RAISED),
            "fg": T.INK_ON_HALO if variant in ("primary", "active", "gold", "warn") else T.INK,
            "parent_bg": parent_bg,
        }
        self._hover = False
        self._pressed = False
        self._photo = None
        super().__init__(parent, bg=parent_bg, bd=0, highlightthickness=0, cursor="hand2" if state != "disabled" else "arrow", takefocus=1)
        self._paint()
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<space>", lambda _e: self.invoke())
        self.bind("<Return>", lambda _e: self.invoke())

    def _measure(self):
        o = self._own
        f = _pil_font(o["font_size"], o["bold"] or o["variant"] in ("primary", "active", "gold"))
        text = o["text"] or ""
        if text:
            bbox = f.getbbox(text)
            tw = bbox[2] - bbox[0]
            th = max(14, bbox[3] - bbox[1])
        else:
            tw, th = 0, 14
        ic_w = 14 if o["icon"] else 0
        gap = 5 if (o["icon"] and text) else 0
        min_w = ic_w + gap + tw + o["padx"] * 2 + 2
        if o["width"] is not None:
            # tk.Button の文字幅相当か px 幅か
            if isinstance(o["width"], int) and o["width"] <= 26:
                min_w = max(min_w, o["width"] * 8 + o["padx"] * 2)
            else:
                min_w = max(min_w, int(o["width"]))
        h = max(th + o["pady"] * 2 + 4, 26 if o["pady"] <= 5 else 30)
        return max(26, int(min_w)), int(h)

    def _paint(self):
        o = self._own
        disabled = str(o["state"]) == "disabled"
        w, h = self._measure()
        cache = _cache_for(self)
        key = ("btn", w, h, o["text"], o["icon"], o["variant"],
               self._hover and not disabled, self._pressed and not disabled,
               disabled, o["parent_bg"], o["chamfer"], o["bold"], o["font_size"])
        photo = cache.get(key)
        if photo is None:
            im = _render_button_pil(
                w, h, o["text"], o["icon"], o["variant"],
                self._hover and not disabled, self._pressed and not disabled,
                disabled, o["parent_bg"], o["chamfer"], o["bold"], o["font_size"],
            )
            photo = ImageTk.PhotoImage(im, master=self.winfo_toplevel())
            cache[key] = photo
        self._photo = photo
        super().configure(image=photo, bg=o["parent_bg"], cursor="arrow" if disabled else "hand2")

    def _set_hover(self, on):
        self._hover = on
        if not on:
            self._pressed = False
        self._paint()

    def _press(self, _e):
        if str(self._own["state"]) != "disabled":
            self._pressed = True
            self._paint()

    def _release(self, e):
        was = self._pressed
        self._pressed = False
        self._paint()
        if was and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self.invoke()

    def invoke(self):
        f = self._own.get("command")
        if str(self._own["state"]) != "disabled" and callable(f):
            return f()

    def configure(self, cnf=None, **kw):
        if isinstance(cnf, str):
            return (cnf, cnf, cnf, "", self._own.get(cnf)) if cnf in self._own else super().configure(cnf)
        if cnf is None and not kw:
            return super().configure()
        data = {**(cnf or {}), **kw}
        if "bg" in data or "background" in data:
            val = data.get("bg", data.get("background"))
            self._own["bg"] = val
            if "variant" not in data:
                mapped = _bg_to_variant(val)
                if mapped:
                    self._own["variant"] = mapped
        for k in ("text", "command", "variant", "icon", "chamfer", "bold", "font_size", "padx", "pady", "width", "state", "fg", "foreground", "parent_bg"):
            if k in data:
                kk = "fg" if k == "foreground" else k
                self._own[kk] = data.pop(k)
        # 無視する標準Tkオプション
        for k in ("bg", "background", "activebackground", "activeforeground", "relief", "bd", "borderwidth",
                  "highlightthickness", "highlightbackground", "highlightcolor", "disabledforeground"):
            data.pop(k, None)
        if data:
            super().configure(**data)
        self._paint()

    config = configure

    def cget(self, name):
        name = {"background": "bg", "foreground": "fg"}.get(name, name)
        if name in self._own:
            return self._own[name]
        return super().cget(name)

    __getitem__ = cget

    def __setitem__(self, name, value):
        self.configure(**{name: value})

    def state(self, statespec=None):
        """ttk.Button 互換の state() ヘルパー。"""
        if statespec is None:
            return ("disabled",) if str(self._own["state"]) == "disabled" else ()
        for s in statespec:
            if s == "disabled":
                self._own["state"] = "disabled"
            elif s == "!disabled":
                self._own["state"] = "normal"
        self._paint()


class HaloSegment(tk.Frame):
    """凹み容器の中に複数の HaloButton を整然と統合するセグメントバー。"""
    def __init__(self, parent, bg=None, **kw):
        super().__init__(parent, bg=T.BORDER, padx=1, pady=1, **kw)
        self.inner = tk.Frame(self, bg=T.VOID, padx=2, pady=2)
        self.inner.pack(fill="both", expand=True)

    def add(self, text, command, icon=None, active=False, padx=9, pady=3, font_size=9, width=None):
        b = HaloButton(
            self.inner, text=text, command=command,
            variant="active" if active else "segment",
            icon=icon, chamfer=3, padx=padx, pady=pady,
            font_size=font_size, width=width, parent_bg=T.VOID,
        )
        b.pack(side="left", padx=1)
        return b


class HaloSection(tk.Frame):
    """蒼晶ダイヤモンド（◆）見出し＋面取り枠＋1px上部リム光を持つセクションカード。"""
    def __init__(self, parent, title, tag="", expand=False, pady=(0, 8), pad=(10, 8)):
        super().__init__(parent, bg=T.BORDER, padx=1, pady=1)
        self.pack(fill="both" if expand else "x", expand=expand, pady=pady)
        # 上部1px蒼晶〜プラチナリム光ライン
        tk.Frame(self, bg=T.BORDER_HI, height=1).pack(fill="x")
        shell = tk.Frame(self, bg=T.SURFACE)
        shell.pack(fill="both", expand=True)
        # 見出し行
        head = tk.Frame(shell, bg=T.SURFACE, padx=pad[0], pady=5)
        head.pack(fill="x")
        tk.Label(head, text="◆", bg=T.SURFACE, fg=T.CRYSTAL, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 6))
        if tag:
            tk.Label(head, text=tag, bg=T.SURFACE, fg=T.HALO, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 8))
        tk.Label(head, text=title, bg=T.SURFACE, fg=T.INK, font=T.ui_font(9, "bold")).pack(side="left")
        self.head_right = tk.Frame(head, bg=T.SURFACE)
        self.head_right.pack(side="right")
        # グラデーション区切り線
        line = tk.Frame(shell, bg=T.BORDER, height=1)
        line.pack(fill="x")
        tk.Frame(line, bg=T.CRYSTAL_DEEP, height=1, width=92).place(x=0, y=0)
        tk.Frame(line, bg=T.HALO_DEEP, height=1, width=32).place(x=0, y=0)
        self.body = tk.Frame(shell, bg=T.SURFACE, padx=pad[0], pady=pad[1])
        self.body.pack(fill="both", expand=True)


class HaloSlider(tk.Canvas):
    """tk.Scale 完全互換の光学タイムラインスライダー（ダイヤモンド再生ヘッド◆）。"""
    def __init__(self, parent, from_=0.0, to=1.0, resolution=0.01, command=None,
                 height=28, bg=None, variable=None, **kw):
        bg = bg or T.BG
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self._from = float(from_)
        self._to = float(to)
        self._res = float(resolution)
        self._var = variable
        self._syncing = False
        self._var_trace = None
        init_val = self._from
        if self._var is not None:
            try:
                init_val = float(self._var.get())
            except Exception:
                init_val = self._from
        self._val = self._clamp(init_val)
        self._cmd = command
        self._h = height
        self._pad = 14
        if self._var is not None:
            self._var_trace = self._var.trace_add("write", self._on_var)
            self.bind("<Destroy>", self._on_destroy, add="+")
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<ButtonPress-1>", self._seek)
        self.bind("<B1-Motion>", self._seek)

    def _on_destroy(self, e):
        if e.widget is self and self._var is not None and self._var_trace is not None:
            try:
                self._var.trace_remove("write", self._var_trace)
            except Exception:
                pass
            self._var_trace = None

    def _on_var(self, *_):
        if self._syncing or self._var is None:
            return
        try:
            nv = self._clamp(self._var.get())
        except Exception:
            return
        self._val = nv
        try:
            if self.winfo_exists():
                self._draw()
        except Exception:
            pass

    def _write_var(self, nv):
        if self._var is None:
            return
        self._syncing = True
        try:
            if isinstance(self._var, tk.IntVar):
                self._var.set(int(round(nv)))
            else:
                self._var.set(nv)
        finally:
            self._syncing = False

    def _clamp(self, v):
        v = min(max(float(v), self._from), max(self._from, self._to))
        if self._res > 0:
            v = round((v - self._from) / self._res) * self._res + self._from
            v = min(max(v, self._from), max(self._from, self._to))
        return v

    def get(self):
        return int(round(self._val)) if isinstance(self._var, tk.IntVar) else self._val

    def set(self, v):
        nv = self._clamp(v)
        self._val = nv
        self._write_var(nv)
        self._draw()

    def cget(self, name):
        if name == "to":
            return self._to
        if name in ("from", "from_"):
            return self._from
        if name == "resolution":
            return self._res
        if name == "variable":
            return self._var
        return super().cget(name)

    __getitem__ = cget

    def config(self, cnf=None, **kw):
        data = {**(cnf or {}), **kw}
        if "to" in data:
            self._to = float(data.pop("to"))
        if "from_" in data:
            self._from = float(data.pop("from_"))
        if "from" in data:
            self._from = float(data.pop("from"))
        if "resolution" in data:
            self._res = float(data.pop("resolution"))
        if "command" in data:
            self._cmd = data.pop("command")
        if data:
            super().config(**data)
        self._val = self._clamp(self._val)
        self._write_var(self._val)
        self._draw()

    configure = config

    def _seek(self, e):
        w = max(self.winfo_width(), 40)
        span = max(1, w - self._pad * 2)
        t = min(max((e.x - self._pad) / span, 0.0), 1.0)
        nv = self._clamp(self._from + (self._to - self._from) * t)
        self._val = nv
        self._write_var(nv)
        self._draw()
        if self._cmd:
            self._cmd(f"{nv:.6g}")

    def _draw(self):
        self.delete("all")
        w = max(self.winfo_width(), 40)
        h = self._h
        y = h // 2 + 5
        x0, x1 = self._pad, w - self._pad
        span = max(1, x1 - x0)
        # 凹みトラック
        self.create_rectangle(x0, y - 3, x1, y + 3, fill=T.VOID, outline=T.BORDER)
        # 精密目盛りティック
        for i in range(21):
            tx = x0 + span * i / 20.0
            major = (i % 5 == 0)
            self.create_line(tx, y - (7 if major else 5), tx, y - 4,
                             fill=T.BORDER_HI if major else T.INK_MUTED, width=1)
        # 進捗バー（光輪ゴールド）
        rng = self._to - self._from
        frac = 0.0 if rng <= 1e-9 else (self._val - self._from) / rng
        kx = x0 + span * frac
        if kx > x0:
            self.create_rectangle(x0 + 1, y - 2, kx, y + 2, fill=T.HALO_DEEP, outline="")
            self.create_line(x0 + 1, y - 1, kx, y - 1, fill=T.HALO, width=2)
        # 蒼晶/ゴールド ダイヤモンド再生ヘッド
        r = 6
        self.create_polygon(kx, y - r, kx + r, y, kx, y + r, kx - r, y,
                            fill=T.HALO, outline=T.CRYSTAL_BRIGHT, width=1.5)
        self.create_polygon(kx, y - 2.5, kx + 2.5, y, kx, y + 2.5, kx - 2.5, y,
                            fill=T.INK_ON_HALO, outline="")
        # 現在時刻マイクロラベル（再生ヘッドと重ならない位置）
        lbl = f"{int(round(self._val))}" if self._res >= 1 else f"{self._val:.2f}"
        self.create_text(min(max(kx, x0 + 16), x1 - 16), 5,
                         text=lbl, fill=T.CRYSTAL_BRIGHT, font=T.mono_font(8))


class ViewportFrame(tk.Frame):
    """3Dビューポートを四隅光学レティクル（ゴールド/蒼晶L字）で額装するコンテナ。"""
    def __init__(self, parent, bg=None, **kw):
        bg = bg or T.VOID
        super().__init__(parent, bg=T.BORDER, padx=1, pady=1, **kw)
        self.inner = tk.Frame(self, bg=bg, padx=2, pady=2)
        self.inner.pack(fill="both", expand=True)
        self._corners = []
        for cx, cy, ax, ay in ((0, 0, "nw", (0, 0)), (1, 0, "ne", (1, 0)), (0, 1, "sw", (0, 1)), (1, 1, "se", (1, 1))):
            col = T.HALO if (cx + cy) % 2 == 0 else T.CRYSTAL
            h_bar = tk.Frame(self, bg=col, width=14, height=2)
            v_bar = tk.Frame(self, bg=col, width=2, height=14)
            h_bar.place(relx=cx, rely=cy, anchor=ax)
            v_bar.place(relx=cx, rely=cy, anchor=ax)
            self._corners.append((h_bar, v_bar))


def telemetry_pill(parent, text="", textvariable=None, bg=None, fg=None, border=None):
    """ファイル名や頂点数などを収める精密ピルバッジ。"""
    bg = bg or T.VOID
    fg = fg or T.CRYSTAL_BRIGHT
    border = border or T.BORDER_HI
    kw = {"textvariable": textvariable} if textvariable is not None else {"text": text}
    lbl = tk.Label(
        parent, bg=bg, fg=fg, font=T.mono_font(8), padx=9, pady=2,
        highlightthickness=1, highlightbackground=border, **kw,
    )
    return lbl


def crystal_divider(parent, bg=None, width=None):
    """中央に極小の蒼晶ダイヤモンドが浮かぶ水平ディバイダ。"""
    bg = bg or T.SURFACE
    c = tk.Canvas(parent, height=9, bg=bg, highlightthickness=0, bd=0, **({"width": width} if width else {}))

    def _draw(_e=None):
        c.delete("all")
        w = max(c.winfo_width(), 20)
        m = w / 2.0
        c.create_line(0, 4, m - 10, 4, fill=T.BORDER)
        c.create_line(m + 10, 4, w, 4, fill=T.BORDER)
        c.create_polygon(m, 1, m + 3.5, 4.5, m, 8, m - 3.5, 4.5, fill=T.CRYSTAL_DEEP, outline=T.CRYSTAL)

    c.bind("<Configure>", _draw)
    return c
