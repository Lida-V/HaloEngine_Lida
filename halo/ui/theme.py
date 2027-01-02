# Copyright (c) 2026 Lida
"""HALO OBSIDIAN — LidaHaloEngine 全デスクトップGUI共通テーマと部品。

黒曜石（Obsidian）の無彩色ダークサーフェスに、光輪シャンパンゴールド（HALO）と
蒼白リム光（RIM）を最小限に効かせた光学精密エンジン調のデザインシステム。
"""
import ctypes
from pathlib import Path
import sys

# ---- カラーパレット（単一正本） ----
VOID = "#090A0D"          # ビューポート・タイムライン・コード/JSON入力欄
BG = "#0F1115"            # ウィンドウ基盤（無彩色オブシディアン）
SURFACE = "#161920"       # サイドパネル・ツールバー・カード面
RAISED = "#1E222C"        # 通常ボタン・ヘッダー・入力要素
HOVER = "#282D3A"         # ホバー・アクティブ面
BORDER = "#2A2F3B"        # 1px ヘアライン境界線
BORDER_HI = "#3D4454"     # 強調境界線・フォーカス枠

HALO = "#E2B86B"          # Halo Gold（主アクセント）
HALO_BRIGHT = "#F2CE88"   # ゴールドホバー
HALO_DEEP = "#8F7035"     # 落ち着いたゴールド枠・装飾線
HALO_TINT = "#252016"     # 選択行・ハイライトの暗ゴールド帯

RIM = "#B8D0F5"           # Celestial Rim（蒼白リム光：技術数値・補助強調）
CRYSTAL = "#8FB8F8"       # Celestial Crystal（リダの蒼晶）
CRYSTAL_BRIGHT = "#C6DCFF"
CRYSTAL_DEEP = "#3A5480"
CRYSTAL_TINT = "#141D2E"

INK = "#EDF0F5"           # 主テキスト
INK_DIM = "#969EAD"       # 補助テキスト・ラベル
INK_MUTED = "#626A7A"     # ヒント・目盛り・無効文字
INK_ON_HALO = "#0D0E12"   # Halo Gold 面上の濃色文字

OK = "#72C49A"
WARN = "#E59A54"
ERR = "#E06464"

PALETTE = {
    "void": VOID, "bg": BG, "surface": SURFACE, "raised": RAISED,
    "hover": HOVER, "border": BORDER, "border_hi": BORDER_HI,
    "halo": HALO, "halo_bright": HALO_BRIGHT, "halo_deep": HALO_DEEP, "halo_tint": HALO_TINT,
    "rim": RIM, "crystal": CRYSTAL, "crystal_bright": CRYSTAL_BRIGHT,
    "crystal_deep": CRYSTAL_DEEP, "crystal_tint": CRYSTAL_TINT,
    "ink": INK, "ink_dim": INK_DIM, "ink_muted": INK_MUTED, "ink_on_halo": INK_ON_HALO,
    "ok": OK, "warn": WARN, "err": ERR,
}

# VFX編集机（halo/vfx/desk.py, inspector.py）が後日1行で合流できる対応定数
VFX_COLORS = {
    "BG": BG, "PANEL": SURFACE, "INK": INK, "DIM": INK_DIM,
    "ACCENT": HALO, "ROW": RAISED, "FILL": HALO_TINT, "HOT": WARN,
    "VOID": VOID, "BORDER": BORDER, "RIM": RIM, "ON_ACCENT": INK_ON_HALO,
}

# ---- アセット解決（リポジトリ実行・zipapp実行の両対応） ----
_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets" / "ui"


def asset_path(name):
    """assets/ui/<name> が実ファイルとして存在すれば返す。zipapp内等は None。"""
    try:
        p = _ASSETS_DIR / name
        if p.is_file():
            return p
    except OSError:
        pass
    return None


def _hex_to_colorref(color):
    """#RRGGBB → Windows COLORREF (0x00BBGGRR)。"""
    c = color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return (b << 16) | (g << 8) | r


# ---- フォント ----
def ui_font(size=10, weight="normal"):
    is_zh = _get_lang() == "zh"
    if sys.platform == "darwin":
        family = "PingFang SC" if is_zh else "Hiragino Sans"
        size = max(size + 1, 11)
    elif sys.platform == "win32":
        family = "Microsoft YaHei UI" if is_zh else "Yu Gothic UI"
    else:
        family = "Noto Sans CJK SC" if is_zh else "Noto Sans CJK JP"
    return (family, size, weight) if weight != "normal" else (family, size)


def mono_font(size=10, weight="normal"):
    family = "Consolas" if sys.platform == "win32" else ("Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
    return (family, size, weight) if weight != "normal" else (family, size)


def brand_font(size=11, weight="bold"):
    family = "Segoe UI" if sys.platform == "win32" else ("SF Pro Display" if sys.platform == "darwin" else "DejaVu Sans")
    return (family, size, weight) if weight != "normal" else (family, size)


# ---- Windows 10/11 DWM ダークタイトルバー ----
def _apply_dwm(window):
    if sys.platform != "win32":
        return
    try:
        if not window.winfo_exists():
            return
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        user32.GetParent.argtypes = [ctypes.c_void_p]
        user32.GetParent.restype = ctypes.c_void_p
        dwmapi.DwmSetWindowAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
        wid = window.winfo_id()
        hwnd = user32.GetParent(ctypes.c_void_p(wid)) or ctypes.c_void_p(wid)
        if not hwnd:
            return
        dark = ctypes.c_int(1)
        caption = ctypes.c_int(_hex_to_colorref(BG))
        border = ctypes.c_int(_hex_to_colorref(BORDER))
        text = ctypes.c_int(_hex_to_colorref(INK))
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))     # IMMERSIVE_DARK_MODE
        dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border), ctypes.sizeof(border)) # BORDER_COLOR
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption)) # CAPTION_COLOR
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))     # TEXT_COLOR
    except Exception:
        pass


def dwm_dark(window):
    """タイトルバーをオブシディアン色に揃える（Windows 11 / 非対応環境は安全に無視）。"""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
    except Exception:
        pass
    _apply_dwm(window)
    try:
        window.after(30, lambda: _apply_dwm(window))
    except Exception:
        pass


def emblem_image(master, size=24):
    """公式エンブレムの PhotoImage を返す（不在時は None）。"""
    import tkinter as tk
    candidates = (f"halo_emblem_{size}.png", "halo_emblem_32.png", "halo_emblem_64.png", "halo_emblem.png")
    for name in candidates:
        p = asset_path(name)
        if p is None:
            continue
        try:
            from PIL import Image, ImageTk
            im = Image.open(p).convert("RGBA")
            if im.size != (size, size):
                im = im.resize((size, size), Image.LANCZOS)
            return ImageTk.PhotoImage(im, master=master)
        except Exception:
            try:
                if name == f"halo_emblem_{size}.png":
                    return tk.PhotoImage(file=str(p), master=master)
            except Exception:
                continue
    return None


def set_icon(window):
    """ウィンドウアイコンを設定（アセット不在やzipapp内では安全にスキップ）。"""
    try:
        img = emblem_image(window, 32)
        if img is not None:
            window._halo_icon = img
            window.iconphoto(True, img)
        if sys.platform == "win32":
            ico = asset_path("halo_icon.ico")
            if ico is not None:
                window.iconbitmap(default=str(ico))
    except Exception:
        pass


def style_toplevel(win):
    """モーダル/サブウィンドウにも HALO OBSIDIAN の地色・アイコン・DWMダークを適用。"""
    try:
        win.configure(bg=BG)
    except Exception:
        pass
    set_icon(win)
    dwm_dark(win)
    return win


def apply(root):
    """Tkルートウィンドウ全体へ HALO OBSIDIAN テーマを一括適用する。"""
    from tkinter import ttk
    root.configure(bg=BG)
    base_font = ui_font(10)
    root.option_add("*Font", base_font)
    # ttk.Combobox のドロップダウンリスト白浮き対策
    root.option_add("*TCombobox*Listbox.background", SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", INK)
    root.option_add("*TCombobox*Listbox.selectBackground", HALO_TINT)
    root.option_add("*TCombobox*Listbox.selectForeground", HALO)
    root.option_add("*TCombobox*Listbox.font", base_font)
    root.option_add("*Listbox.background", VOID)
    root.option_add("*Listbox.foreground", INK)
    root.option_add("*Listbox.selectBackground", HALO_TINT)
    root.option_add("*Listbox.selectForeground", HALO)
    root.option_add("*Menu.background", SURFACE)
    root.option_add("*Menu.foreground", INK)
    root.option_add("*Menu.activeBackground", HALO_TINT)
    root.option_add("*Menu.activeForeground", HALO)
    root.option_add("*Menu.disabledForeground", INK_MUTED)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure(".", font=base_font, background=BG, foreground=INK,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=VOID,
                    troughcolor=VOID, fieldbackground=VOID, insertcolor=HALO,
                    selectbackground=HALO_TINT, selectforeground=HALO)

    # Frame
    style.configure("TFrame", background=BG)
    style.configure("Surface.TFrame", background=SURFACE)
    style.configure("Void.TFrame", background=VOID)
    style.configure("Card.TFrame", background=SURFACE, relief="solid", borderwidth=1, bordercolor=BORDER)

    # Label
    style.configure("TLabel", background=BG, foreground=INK)
    style.configure("Surface.TLabel", background=SURFACE, foreground=INK)
    style.configure("Dim.TLabel", background=BG, foreground=INK_DIM)
    style.configure("Muted.TLabel", background=BG, foreground=INK_MUTED)
    style.configure("Accent.TLabel", background=BG, foreground=HALO)
    style.configure("Rim.TLabel", background=BG, foreground=RIM)
    style.configure("Title.TLabel", background=BG, foreground=INK, font=ui_font(10, "bold"))
    style.configure("Section.TLabel", background=BG, foreground=HALO, font=ui_font(9, "bold"))

    # Button
    style.configure("TButton", font=ui_font(9), padding=(10, 5),
                    background=RAISED, foreground=INK, bordercolor=BORDER,
                    lightcolor=RAISED, darkcolor=RAISED, relief="flat", borderwidth=1,
                    focuscolor=HALO_DEEP)
    style.map("TButton",
              background=[("disabled", SURFACE), ("pressed", HOVER), ("active", HOVER)],
              foreground=[("disabled", INK_MUTED), ("active", INK)],
              bordercolor=[("focus", HALO_DEEP), ("active", BORDER_HI), ("!active", BORDER)])

    for primary_name in ("Halo.TButton", "Go.TButton"):
        style.configure(primary_name, font=ui_font(9, "bold"), padding=(12, 5),
                        background=HALO, foreground=INK_ON_HALO, bordercolor=HALO,
                        lightcolor=HALO, darkcolor=HALO_DEEP, relief="flat", borderwidth=1,
                        focuscolor=HALO_BRIGHT)
        style.map(primary_name,
                  background=[("disabled", SURFACE), ("pressed", HALO_DEEP), ("active", HALO_BRIGHT)],
                  foreground=[("disabled", INK_MUTED), ("active", INK_ON_HALO)],
                  bordercolor=[("disabled", BORDER), ("active", HALO_BRIGHT)])

    style.configure("Ghost.TButton", font=ui_font(9), padding=(8, 4),
                    background=BG, foreground=INK_DIM, bordercolor=BG, borderwidth=0)
    style.map("Ghost.TButton",
              background=[("active", SURFACE)],
              foreground=[("active", HALO)])

    # Entry
    style.configure("TEntry", fieldbackground=VOID, foreground=INK, insertcolor=HALO,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=(6, 4))
    style.map("TEntry",
              fieldbackground=[("disabled", SURFACE), ("readonly", SURFACE), ("focus", VOID)],
              foreground=[("disabled", INK_MUTED)],
              bordercolor=[("focus", HALO_DEEP), ("!focus", BORDER)])

    # Combobox
    style.configure("TCombobox", fieldbackground=VOID, background=RAISED, foreground=INK,
                    arrowcolor=HALO, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    insertcolor=HALO, padding=(6, 4))
    style.map("TCombobox",
              fieldbackground=[("readonly", VOID), ("disabled", SURFACE), ("active", VOID)],
              background=[("active", HOVER), ("pressed", HOVER), ("readonly", RAISED)],
              foreground=[("readonly", INK), ("disabled", INK_MUTED)],
              arrowcolor=[("disabled", INK_MUTED), ("active", HALO_BRIGHT)],
              bordercolor=[("focus", HALO_DEEP), ("active", BORDER_HI), ("!focus", BORDER)],
              selectbackground=[("readonly", VOID)],
              selectforeground=[("readonly", INK)])

    # Notebook
    style.configure("TNotebook", background=BG, bordercolor=BORDER, borderwidth=0, tabmargins=(0, 2, 0, 0))
    style.configure("TNotebook.Tab", background=SURFACE, foreground=INK_DIM,
                    bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE,
                    padding=(12, 6), font=ui_font(9))
    style.map("TNotebook.Tab",
              background=[("selected", RAISED), ("active", HOVER)],
              foreground=[("selected", HALO), ("active", INK)],
              bordercolor=[("selected", HALO_DEEP), ("!selected", BORDER)])

    # Checkbutton / Radiobutton（clam テーマは indicatorbackground / indicatorforeground を使用）
    for kind in ("TCheckbutton", "TRadiobutton"):
        style.configure(kind, background=BG, foreground=INK,
                        indicatorbackground=VOID, indicatorforeground=INK_ON_HALO,
                        upperbordercolor=BORDER_HI, lowerbordercolor=BORDER_HI,
                        indicatormargin=4, focuscolor=BG)
        style.map(kind,
                  background=[("active", BG)],
                  foreground=[("disabled", INK_MUTED), ("selected", INK), ("active", HALO_BRIGHT)],
                  indicatorbackground=[("selected", HALO), ("pressed", HALO_DEEP), ("active", HOVER), ("!selected", VOID)],
                  indicatorforeground=[("selected", INK_ON_HALO), ("!selected", VOID)],
                  upperbordercolor=[("selected", HALO), ("active", HALO_DEEP), ("!selected", BORDER_HI)],
                  lowerbordercolor=[("selected", HALO), ("active", HALO_DEEP), ("!selected", BORDER_HI)])

    # Scale
    style.configure("TScale", background=BG, troughcolor=VOID, bordercolor=BORDER,
                    sliderrelief="flat", sliderthickness=14)
    style.configure("Horizontal.TScale", background=HALO, troughcolor=SURFACE,
                    bordercolor=BORDER, lightcolor=HALO_BRIGHT, darkcolor=HALO_DEEP)
    style.map("Horizontal.TScale",
              background=[("active", HALO_BRIGHT), ("!active", HALO)])

    # Progressbar
    style.configure("Horizontal.TProgressbar", background=HALO, troughcolor=VOID,
                    bordercolor=BORDER, lightcolor=HALO, darkcolor=HALO_DEEP, thickness=4)

    # Panedwindow / Separator / Scrollbar
    style.configure("TPanedwindow", background=BG)
    style.configure("Sash", sashthickness=5, gripcount=0, background=BORDER)
    style.configure("TSeparator", background=BORDER)
    style.configure("TScrollbar", background=RAISED, troughcolor=VOID, bordercolor=VOID,
                    arrowcolor=INK_DIM, gripcount=0, relief="flat", borderwidth=0)
    style.map("TScrollbar",
              background=[("active", BORDER_HI), ("pressed", HALO_DEEP)],
              arrowcolor=[("active", HALO)])

    set_icon(root)
    dwm_dark(root)
    return style


# ---- 共通UI部品 ----
def _draw_emblem_canvas(parent, size=24):
    import tkinter as tk
    c = tk.Canvas(parent, width=size, height=size, bg=SURFACE, highlightthickness=0, bd=0)
    m = size / 2
    r1, r2 = size * 0.42, size * 0.28
    c.create_oval(m - r1, m - r1, m + r1, m + r1, outline=HALO, width=1.4)
    c.create_oval(m - r2, m - r2, m + r2, m + r2, outline=HALO_DEEP, width=1)
    # 4点星芒
    p = size * 0.16
    c.create_line(m - p, m, m + p, m, fill=RIM, width=1.2)
    c.create_line(m, m - p, m, m + p, fill=RIM, width=1.2)
    c.create_oval(m - 1.5, m - 1.5, m + 1.5, m + 1.5, fill=INK, outline="")
    return c


def _t(ja, en=None, zh=None):
    """i18n ヘルパー（並列起動時の未作成フォールバック付き）。"""
    try:
        from .. import i18n
        return i18n.t(ja, en, zh)
    except Exception:
        return ja


def _get_lang():
    try:
        from .. import i18n
        return i18n.get_lang()
    except Exception:
        return "ja"


def _toggle_lang():
    from .. import i18n
    return i18n.toggle_lang(persist=True)


def header(parent, module, subtitle_var=None, subtitle_text="", right_builder=None, compact=False,
           on_lang_change=None):
    """全デスクトップツール共通の HALO CELESTIAL OBSIDIAN ヘッダーバー。"""
    import tkinter as tk
    from tkinter import messagebox
    from .widgets import HaloButton
    h_px = 38 if compact else 46
    wrap = tk.Frame(parent, bg=SURFACE)
    bar = tk.Frame(wrap, bg=SURFACE, height=h_px)
    bar.pack(fill="x")
    bar.pack_propagate(False)

    # 背景に光学ヘッダーテクスチャを敷く
    strip_p = asset_path("halo_header_strip.png")
    if strip_p is not None:
        try:
            from PIL import Image, ImageTk
            im = Image.open(strip_p).convert("RGB").resize((1600, h_px), Image.LANCZOS)
            photo = ImageTk.PhotoImage(im, master=bar)
            bg_lbl = tk.Label(bar, image=photo, bg=SURFACE, bd=0)
            bg_lbl._halo_strip = photo
            bg_lbl.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        except Exception:
            pass

    left = tk.Frame(bar, bg=SURFACE, padx=14)
    left.pack(side="left", fill="y")

    img = emblem_image(left, 22 if compact else 26)
    if img is not None:
        mark = tk.Label(left, image=img, bg=SURFACE, bd=0)
        mark._halo_img = img
        mark.pack(side="left", padx=(0, 9), pady=4)
    else:
        _draw_emblem_canvas(left, 22 if compact else 26).pack(side="left", padx=(0, 9), pady=4)

    tk.Label(left, text="HALO", font=brand_font(10 if compact else 11, "bold"),
             bg=SURFACE, fg=HALO).pack(side="left")
    tk.Label(left, text=" ◆ ", font=brand_font(8 if compact else 9, "normal"),
             bg=SURFACE, fg=CRYSTAL).pack(side="left")
    tk.Label(left, text=module, font=brand_font(10 if compact else 11, "bold"),
             bg=SURFACE, fg=INK).pack(side="left")

    if subtitle_var is not None or subtitle_text:
        kw = {"textvariable": subtitle_var} if subtitle_var is not None else {"text": subtitle_text}
        tk.Label(
            left, bg=VOID, fg=CRYSTAL_BRIGHT, font=mono_font(8), anchor="w",
            padx=8, pady=2, highlightthickness=1, highlightbackground=BORDER_HI, **kw
        ).pack(side="left", padx=(14, 6))

    right = tk.Frame(bar, bg=SURFACE, padx=12)
    right.pack(side="right", fill="y")
    right_inner = tk.Frame(right, bg=SURFACE)
    right_inner.pack(side="right", expand=True)

    lang_btn_ref = {}

    def _lang_label(code):
        return {"en": "EN → JA", "ja": "JA → 中文", "zh": "中文 → EN"}.get(code, "EN → JA")

    def _on_toggle():
        try:
            new_lang = _toggle_lang()
        except Exception as exc:
            messagebox.showwarning(
                "Language",
                _t(
                    f"言語切替モジュールがまだ利用できません: {exc}",
                    f"Language module unavailable: {exc}",
                    f"语言切换模块暂不可用: {exc}",
                ),
                parent=parent,
            )
            return
        btn = lang_btn_ref.get("btn")
        if btn is not None and btn.winfo_exists():
            btn.configure(text=_lang_label(new_lang))
        if on_lang_change is not None:
            on_lang_change()
        else:
            if new_lang == "en":
                title, msg = "Language", "Language switched to English. Newly opened windows will use English."
            elif new_lang == "zh":
                title, msg = "语言", "显示语言已切换为简体中文。新打开的窗口将使用简体中文。"
            else:
                title, msg = "言語", "表示言語を日本語に切り替えました。新しく開く画面から日本語になります。"
            messagebox.showinfo(title, msg, parent=parent)

    if right_builder is not None:
        right_builder(right_inner)

    lang_btn = HaloButton(
        right_inner, text=_lang_label(_get_lang()), command=_on_toggle,
        variant="crystal", parent_bg=SURFACE, padx=8, pady=2, font_size=8,
    )
    lang_btn.pack(side="left", padx=(6, 0))
    lang_btn_ref["btn"] = lang_btn

    # 下部ヘアライン（光輪ゴールド → 蒼晶 → 境界線）
    line = tk.Frame(wrap, bg=BORDER, height=2 if not compact else 1)
    line.pack(fill="x")
    tk.Frame(line, bg=CRYSTAL_DEEP, height=2, width=420).place(x=0, y=0)
    tk.Frame(line, bg=HALO_DEEP, height=2, width=210).place(x=0, y=0)
    tk.Frame(line, bg=HALO, height=2, width=78).place(x=0, y=0)
    return wrap


def button(parent, text, command, primary=False, active=False, side=None, padx=10, pady=4,
           icon=None, variant=None, **kw):
    """45°面取り・スペキュラリム光・精密アイコン付きの HaloButton。"""
    from .widgets import HaloButton
    v = variant or ("primary" if primary else "active" if active else "normal")
    b = HaloButton(parent, text=text, command=command, variant=v, icon=icon,
                   padx=padx, pady=pady, **kw)
    if side is not None:
        b.pack(side=side, padx=2)
    return b


def status_bar(parent, textvariable=None, text="", padx=12, pady=5):
    import tkinter as tk
    wrap = tk.Frame(parent, bg=SURFACE)
    tk.Frame(wrap, bg=BORDER, height=1).pack(fill="x")
    kw = {"textvariable": textvariable} if textvariable is not None else {"text": text}
    lbl = tk.Label(wrap, anchor="w", bg=SURFACE, fg=RIM, font=ui_font(9), padx=padx, pady=pady, **kw)
    lbl.pack(fill="x")
    return wrap, lbl


def section_label(parent, text, pady=(8, 3)):
    import tkinter as tk
    lbl = tk.Label(parent, text=text, bg=parent.cget("bg"), fg=HALO,
                   font=ui_font(9, "bold"), anchor="w")
    lbl.pack(fill="x", pady=pady)
    return lbl


def styled_listbox(parent, **kw):
    import tkinter as tk
    opts = dict(
        bg=VOID, fg=INK,
        selectbackground=HALO_TINT, selectforeground=HALO,
        relief="flat", bd=0,
        highlightthickness=1, highlightbackground=BORDER, highlightcolor=HALO_DEEP,
        activestyle="none", exportselection=False,
        font=ui_font(9),
    )
    opts.update(kw)
    return tk.Listbox(parent, **opts)


def styled_text(parent, **kw):
    import tkinter as tk
    opts = dict(
        bg=VOID, fg=INK, insertbackground=HALO,
        selectbackground=HALO_TINT, selectforeground=HALO,
        relief="flat", bd=0,
        highlightthickness=1, highlightbackground=BORDER, highlightcolor=HALO_DEEP,
        padx=10, pady=8, font=mono_font(10),
    )
    opts.update(kw)
    return tk.Text(parent, **opts)


def license_bar(parent, *, pack=False, pady=0):
    """非商用・更新案内時のみスリムな FANBOX + Tripo アフィリエイト案内バーを返す（商用パッチ適用済みは None）。"""
    import tkinter as tk
    import webbrowser
    try:
        from .. import license as _license
    except ImportError:
        return None
    st = _license.status()
    if st.get("commercial"):
        return None
    from .widgets import HaloButton

    fanbox_url = st.get("fanbox_url") or st.get("booth_url") or "https://lida-vt.fanbox.cc/plans"
    tripo = st.get("tripo") or {}
    show_tripo = bool(tripo.get("show", True))
    reg_url = tripo.get("register_url") or "https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86"
    topup_url = tripo.get("topup_url") or "https://developers.tripo3d.ai/?invite=U2UHUNVKWZ"
    major = st.get("engine_major", 1)

    bar = tk.Frame(parent, bg=BORDER_HI, padx=1, pady=1)

    # Row 1: FANBOX 商用ライセンス案内
    row1 = tk.Frame(bar, bg=SURFACE, padx=12, pady=4)
    row1.pack(fill="x")
    if st.get("state") == "upgrade_required":
        msg = _t(
            f"◆ {st['badge']}  │  公式 FANBOX で v{major} 更新ライセンスをご確認ください",
            f"◆ {st['badge']}  │  Renew your v{major} commercial license on official FANBOX",
            f"◆ {st['badge']}  │  请前往官方 FANBOX 了解 v{major} 升级授权方案",
        )
    else:
        msg = _t(
            f"◆ {st['badge']}  │  商用利用には公式 FANBOX（個人/法人・v{major}.x込み）をご利用ください",
            f"◆ {st['badge']}  │  Commercial use requires a Personal/Corporate plan on FANBOX (incl. v{major}.x)",
            f"◆ {st['badge']}  │  商业使用请在官方 FANBOX 选择个人/企业方案（含 v{major}.x 更新）",
        )
    tk.Label(row1, text=msg, bg=SURFACE, fg=HALO, font=ui_font(9), anchor="w").pack(
        side="left", fill="x", expand=True
    )
    tk.Button(
        row1, text="×", command=bar.destroy,
        bg=SURFACE, fg=INK_DIM, activebackground=HOVER,
        activeforeground=INK, relief="flat", bd=0, padx=6, pady=2,
        cursor="hand2", font=ui_font(9),
    ).pack(side="right", padx=(6, 0))
    HaloButton(
        row1, text=_t("FANBOX", "FANBOX Plans", "FANBOX 方案"), variant="primary",
        command=lambda url=fanbox_url: webbrowser.open(url),
        parent_bg=SURFACE, padx=10, pady=2, font_size=8,
    ).pack(side="right")

    # Row 2: Tripo 3D アフィリエイト案内（商用版は bar ごと非表示）
    if show_tripo:
        tk.Frame(bar, bg=BORDER, height=1).pack(fill="x")
        row2 = tk.Frame(bar, bg=VOID, padx=12, pady=3)
        row2.pack(fill="x")
        tripo_msg = _t(
            "◆ Tripo ご登録で 500クレジット＋Pro/Max初月60%OFF＋1000 APIクレジット ✨  │  API追加購入 10% OFF",
            "◆ Tripo Sign-up: 500 credits + 60% OFF 1st mo Pro/Max + 1000 API credits  │  API Top-up 10% OFF",
            "◆ Tripo 注册赠 500 积分＋Pro/Max 首月 6 折＋1000 API 积分 ✨  │  API 充值享 9 折",
        )
        tk.Label(row2, text=tripo_msg, bg=VOID, fg=CRYSTAL_BRIGHT, font=ui_font(8), anchor="w").pack(
            side="left", fill="x", expand=True
        )
        HaloButton(
            row2, text=_t("API 10% OFF", "API 10% OFF", "API 9折"), variant="normal",
            command=lambda url=topup_url: webbrowser.open(url),
            parent_bg=VOID, padx=8, pady=1, font_size=8,
        ).pack(side="right", padx=(4, 0))
        HaloButton(
            row2, text=_t("Tripo 登録", "Tripo Sign-up", "注册 Tripo"), variant="crystal",
            command=lambda url=reg_url: webbrowser.open(url),
            parent_bg=VOID, padx=8, pady=1, font_size=8,
        ).pack(side="right")

    if pack:
        bar.pack(fill="x", pady=pady)
    return bar
