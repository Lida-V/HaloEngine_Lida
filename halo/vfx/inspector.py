# Copyright (c) 2026 Lida
"""VX29 部品の積み重ねで直す画面。編集机（desk.py）の「部品」の欄。

左に放出源（層）の一覧、右に選んだ層の部品を上から順に並べる。項目は stack.py の表から作るので、項目を足すとここにも出る。
  数      横にドラッグ。ダブルクリックで入力。右クリックで既定値・調整の一覧へ出す
  曲線    点をドラッグ。空いた所をダブルクリックで点を足し、点を右クリックで消す
  色の帯  色をクリックで選ぶ。＋－で段を増減"""
import json
import tkinter as tk
from tkinter import ttk, colorchooser, filedialog
from . import finish, recipes, solid, stack
from ..core import mac_tk

BG, PANEL, INK, DIM, ACCENT = "#10141d", "#1c2230", "#eef4ff", "#9daec6", "#7ce7d4"
ROW, FILL, HOT = "#262e40", "#35506c", "#ffb27c"
FONT, SMALL = ("Yu Gothic UI", 10), ("Yu Gothic UI", 9)


def button(parent, text, fn, hot=False, **k):
    return mac_tk.button(tk)(parent, text=text, command=fn, bg=ACCENT if hot else PANEL, fg=BG if hot else INK, relief="flat", borderwidth=0,
                             activebackground=DIM, font=SMALL, **{"padx": 8, "pady": 3, **k})


def short(v):
    return f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


class Bar(tk.Canvas):
    """数1つ。塗りの長さが値の位置"""
    def __init__(s, parent, lo, hi, value, fn, whole=False, unit="", width=110, menu=None):
        super().__init__(parent, width=width, height=22, bg=ROW, highlightthickness=0, cursor="sb_h_double_arrow")
        s.lo, s.hi, s.v, s.fn, s.whole, s.unit, s.entry, s.menu = lo, hi, value, fn, whole, unit, None, menu
        s.from_x = None
        s.bind("<Configure>", lambda e: s.draw())
        s.bind("<ButtonPress-1>", s.press)
        s.bind("<B1-Motion>", s.drag)
        s.bind("<Double-Button-1>", lambda e: s.type())
        mac_tk.right(s, lambda e: s.menu and s.menu(e))

    def set(s, v):
        s.v = v
        s.draw()

    def draw(s):
        w = max(s.winfo_width(), 20)
        s.delete("all")
        v = s.v if isinstance(s.v, (int, float)) else 0
        a, b = (min(max((x-s.lo)/((s.hi-s.lo) or 1), 0), 1)*w for x in (min(max(0, s.lo), s.hi), v))
        s.create_rectangle(min(a, b), 0, max(a, b), 22, fill=FILL, outline="")
        s.create_line(b, 0, b, 22, fill=ACCENT, width=2)
        s.create_text(w/2, 11, text="—" if s.v is None else short(s.v)+(" "+s.unit if s.unit else ""), fill=INK, font=SMALL)

    def press(s, e):
        s.from_x, s.start = e.x, s.v if isinstance(s.v, (int, float)) else (0 if s.lo <= 0 <= s.hi else s.lo)

    def drag(s, e):
        if s.from_x is None or abs(e.x-s.from_x) < 2 and s.v == s.start:
            return
        fine = .1 if e.state & 1 else 1.                 # Shift で細かく
        v = min(max(s.start+(e.x-s.from_x)/max(s.winfo_width(), 1)*(s.hi-s.lo)*fine, min(s.lo, s.start)), max(s.hi, s.start))
        step = (s.hi-s.lo)/400
        v = round(v) if s.whole else round(v, 4 if step < .002 else 3 if step < .02 else 2)
        if v != s.v:
            s.set(v)
            s.fn(v, True)

    def type(s):
        s.from_x = None
        s.entry = e = tk.Entry(s, font=SMALL, bg=INK, fg=BG, relief="flat", justify="center")
        e.insert(0, "" if s.v is None else short(s.v))
        e.select_range(0, "end")
        e.place(x=0, y=0, relwidth=1, height=22)
        e.focus_set()
        def done(_=None):
            text, s.entry = e.get().strip(), None
            e.destroy()
            try:
                v = int(text) if s.whole else float(text)
            except ValueError:
                return
            if v != s.v:
                s.fn(v, False)
        e.bind("<Return>", done)
        e.bind("<FocusOut>", done)
        e.bind("<Escape>", lambda _: e.destroy())


class Curve(tk.Canvas):
    """[[時刻, 値], …] の折れ線"""
    H, PAD = 78, 9

    def __init__(s, parent, lo, hi, end, value, fn):
        super().__init__(parent, width=200, height=s.H, bg=ROW, highlightthickness=0)
        s.lo, s.hi, s.end, s.v, s.fn, s.i = lo, hi, end, value, fn, None
        s.bind("<Configure>", lambda e: s.draw())
        s.bind("<ButtonPress-1>", s.press)
        s.bind("<B1-Motion>", s.drag)
        s.bind("<Double-Button-1>", s.more)
        mac_tk.right(s, s.less)

    def set(s, v, end=None):
        s.v, s.end = v, end or s.end
        s.draw()

    def range(s):
        ys = [y for _, y in s.v]
        return min(s.lo, *ys), max(s.hi, *ys), max(s.end, s.v[-1][0], 1e-3)

    def at(s, k):
        lo, hi, end = s.range()
        w = max(s.winfo_width(), 40)-2*s.PAD
        return s.PAD+k[0]/end*w, s.PAD+(hi-k[1])/((hi-lo) or 1)*(s.H-2*s.PAD)

    def back(s, x, y):
        lo, hi, end = s.range()
        w = max(s.winfo_width(), 40)-2*s.PAD
        return round(min(max((x-s.PAD)/w, 0), 1)*end, 3), round(hi-min(max((y-s.PAD)/(s.H-2*s.PAD), 0), 1)*(hi-lo), 3)

    def draw(s):
        s.delete("all")
        lo, hi, end = s.range()
        P = [s.at(k) for k in s.v]
        W = max(s.winfo_width(), 40)
        for q in (0, .25, .5, .75, 1):
            x = s.PAD+q*(W-2*s.PAD)
            s.create_line(x, 0, x, s.H, fill="#30394d")
        if lo < 0 < hi:
            y = s.at((0, 0))[1]
            s.create_line(0, y, W, y, fill="#46526b")
        line = [(s.PAD, P[0][1]), *P, (W-s.PAD, P[-1][1])]
        s.create_line(*[c for p in line for c in p], fill=ACCENT, width=2)
        for i, (x, y) in enumerate(P):
            s.create_oval(x-4, y-4, x+4, y+4, fill=HOT if i == s.i else INK, outline="")
        s.create_text(W-4, 2, text=short(float(hi)), anchor="ne", fill=DIM, font=("Consolas", 8))
        s.create_text(W-4, s.H-2, text=short(float(lo)), anchor="se", fill=DIM, font=("Consolas", 8))
        if s.i is not None and s.i < len(s.v):
            s.create_text(6, 2, text=f"{short(float(s.v[s.i][0]))} → {short(float(s.v[s.i][1]))}", anchor="nw", fill=HOT, font=("Consolas", 9))

    def near(s, e):
        d = [((x-e.x)**2+(y-e.y)**2, i) for i, (x, y) in enumerate(map(s.at, s.v))]
        return min(d)[1] if min(d)[0] < 120 else None

    def press(s, e):
        s.i = s.near(e)
        s.draw()

    def drag(s, e):
        if s.i is None:
            return
        t, y = s.back(e.x, e.y)
        lo = s.v[s.i-1][0]+.001 if s.i else 0
        hi = s.v[s.i+1][0]-.001 if s.i+1 < len(s.v) else s.range()[2]
        s.v = [list(k) for k in s.v]
        s.v[s.i] = [round(min(max(t, lo), hi), 3) if s.i else s.v[0][0], y]
        s.draw()
        s.fn(s.v, True)

    def more(s, e):
        if s.near(e) is None:
            k = list(s.back(e.x, e.y))
            if all(abs(k[0]-t) > .002 for t, _ in s.v):
                s.v = sorted([*map(list, s.v), k])
                s.i = s.v.index(k)
                s.draw()
                s.fn(s.v, False)

    def less(s, e):
        i = s.near(e)
        if i and len(s.v) > 2:                           # 最初の点は残す
            s.v, s.i = [list(k) for j, k in enumerate(s.v) if j != i], None
            s.draw()
            s.fn(s.v, False)


class Ramp(tk.Frame):
    """色の帯。左が暗い所、右が明るい所"""
    def __init__(s, parent, value, fn):
        super().__init__(parent, bg=PANEL)
        s.v, s.fn = value, fn
        s.c = tk.Canvas(s, width=110, height=26, bg=ROW, highlightthickness=0, cursor="hand2")
        s.c.pack(side="left", fill="x", expand=True)
        s.c.bind("<Configure>", lambda e: s.draw())
        s.c.bind("<Button-1>", s.pick)
        button(s, "＋", lambda: s.count(1), padx=5).pack(side="left", padx=(4, 2))
        button(s, "－", lambda: s.count(-1), padx=5).pack(side="left")

    def set(s, v):
        s.v = v
        s.draw()

    def draw(s):
        w = max(s.c.winfo_width(), 40)
        rgb = [[int(c[i:i+2], 16) for i in (1, 3, 5)] for c in s.v]
        s.c.delete("all")
        for x in range(0, w, 3):
            k = x/w*(len(rgb)-1)
            i = min(int(k), len(rgb)-2)
            s.c.create_rectangle(x, 0, x+3, 16, outline="", fill="#%02x%02x%02x" % tuple(round(a+(b-a)*(k-i)) for a, b in zip(rgb[i], rgb[i+1])))
        for i, c in enumerate(s.v):
            x = w*(i+.5)/len(s.v)
            s.c.create_rectangle(x-w/len(s.v)/2+1, 18, x+w/len(s.v)/2-1, 26, fill=c, outline="#5a667e")

    def pick(s, e):
        i = min(int(e.x/max(s.c.winfo_width(), 1)*len(s.v)), len(s.v)-1)
        c = colorchooser.askcolor(s.v[i], parent=s, title=f"{i+1} 番目の色")[1]
        if c:
            s.fn([c if j == i else x for j, x in enumerate(s.v)], False)

    def count(s, k):
        if k > 0 and len(s.v) < 12:
            s.fn([*s.v, s.v[-1]], False)
        elif k < 0 and len(s.v) > 2:
            s.fn(s.v[:-1], False)


class Stops(tk.Canvas):
    """[[時刻, 色], …]。目印をドラッグで時刻、クリックで色、空いた所をダブルクリックで追加、右クリックで消す"""
    def __init__(s, parent, value, fn):
        super().__init__(parent, width=110, height=30, bg=ROW, highlightthickness=0, cursor="hand2")
        s.v, s.fn, s.i, s.moved = value, fn, None, False
        s.bind("<Configure>", lambda e: s.draw())
        s.bind("<ButtonPress-1>", s.press)
        s.bind("<B1-Motion>", s.drag)
        s.bind("<ButtonRelease-1>", s.pick)
        s.bind("<Double-Button-1>", s.more)
        mac_tk.right(s, s.less)

    def set(s, v):
        s.v = v
        s.draw()

    def color(s, t):
        a = [k[0] for k in s.v]
        i = max(0, min(sum(x <= t for x in a)-1, len(a)-2))
        k = min(max((t-a[i])/(a[i+1]-a[i]), 0), 1)
        x, y = ([int(s.v[j][1][c:c+2], 16) for c in (1, 3, 5)] for j in (i, i+1))
        return "#%02x%02x%02x" % tuple(round(p+(q-p)*k) for p, q in zip(x, y))

    def span(s):
        return max(s.winfo_width(), 40)-12

    def draw(s):
        s.delete("all")
        w = s.span()
        for x in range(0, w, 3):
            s.create_rectangle(6+x, 0, 9+x, 18, fill=s.color(x/w), outline="")
        for i, (t, c) in enumerate(s.v):
            x = 6+t*w
            s.create_polygon(x, 17, x-5, 29, x+5, 29, fill=c, outline=HOT if i == s.i else INK)

    def near(s, e):
        d = [(abs(6+t*s.span()-e.x), i) for i, (t, _) in enumerate(s.v)]
        return min(d)[1] if min(d)[0] < 9 else None

    def press(s, e):
        s.i, s.moved = s.near(e), False
        s.draw()

    def drag(s, e):
        if s.i in (None, 0, len(s.v)-1):                 # 両端は動かさない
            return
        t = min(max((e.x-6)/s.span(), s.v[s.i-1][0]+.01), s.v[s.i+1][0]-.01)
        s.v, s.moved = [[round(t, 3), k[1]] if j == s.i else k for j, k in enumerate(s.v)], True
        s.draw()
        s.fn(s.v, True)

    def pick(s, e):
        if s.i is not None and not s.moved and e.y > 14:
            c = colorchooser.askcolor(s.v[s.i][1], parent=s)[1]
            if c:
                s.fn([[k[0], c] if j == s.i else k for j, k in enumerate(s.v)], False)

    def more(s, e):
        t = round(min(max((e.x-6)/s.span(), 0), 1), 3)
        if s.near(e) is None and len(s.v) < 8:
            s.fn(sorted([*s.v, [t, s.color(t)]]), False)

    def less(s, e):
        i = s.near(e)
        if i not in (None, 0, len(s.v)-1):
            s.fn([k for j, k in enumerate(s.v) if j != i], False)


class Inspector(tk.Frame):
    def __init__(s, parent, desk):
        super().__init__(parent, bg=BG)
        s.desk, s.key, s.shape, s.widgets, s.closed, s.wait = desk, None, None, {}, set(), None
        side = tk.Frame(s, bg=BG)
        side.pack(side="left", fill="y", padx=(0, 8))
        s.list = tk.Canvas(side, width=196, height=420, bg=PANEL, highlightthickness=0)
        s.list.pack(fill="y", expand=True)
        s.list.bind("<Button-1>", s.click)
        s.list.bind("<Double-Button-1>", lambda e: s.rename())
        mac_tk.wheel(s.list, lambda e: s.list.yview_scroll(-1 if e.delta > 0 else 1, "units"), step=True)
        button(side, "＋ ひな形から足す", s.recipes, True).pack(fill="x", pady=(6, 4))
        button(side, "ガイド（作り方と演出）", s.guide).pack(fill="x", pady=(0, 4))
        row = tk.Frame(side, bg=BG)
        row.pack(fill="x")
        for text, fn in (("複製", lambda: desk.change("copy")), ("消す", s.delete), ("↑", lambda: s.move(-1)), ("↓", lambda: s.move(1))):
            button(row, text, fn).pack(side="left", padx=(0, 4), expand=True, fill="x")
        right = tk.Frame(s, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        s.head = tk.Frame(right, bg=BG)
        s.head.pack(fill="x", pady=(0, 4))
        s.title = tk.Label(s.head, bg=BG, fg=ACCENT, font=("Yu Gothic UI", 12, "bold"), anchor="w")
        s.title.pack(side="left")
        s.plus = button(s.head, "＋ 部品を足す", s.menu, True)
        s.plus.pack(side="right")
        s.view = tk.Canvas(right, width=400, height=420, bg=BG, highlightthickness=0)
        bar = ttk.Scrollbar(right, command=s.view.yview)
        bar.pack(side="right", fill="y")
        s.view.config(yscrollcommand=bar.set)
        s.view.pack(side="left", fill="both", expand=True)
        s.body = tk.Frame(s.view, bg=BG)
        s.hold = s.view.create_window(0, 0, window=s.body, anchor="nw")
        s.body.bind("<Configure>", lambda e: s.view.config(scrollregion=s.view.bbox("all")))
        s.view.bind("<Configure>", lambda e: s.view.itemconfig(s.hold, width=e.width))
        mac_tk.wheel(s, s.wheel, step=True, everywhere=True)

    # ---- 一覧
    def wheel(s, e):
        w = s.winfo_containing(e.x_root, e.y_root)
        if w is not None and str(w).startswith(str(s.view)):
            s.view.yview_scroll(-1 if e.delta > 0 else 1, "units")

    @property
    def name(s):
        return s.desk.layer.get()

    @property
    def layer(s):
        return next((q for q in s.desk.design["layers"] if q["name"] == s.name), None)

    def names(s):
        c, d = s.list, s.desk.design
        c.delete("all")
        for i, q in enumerate(d["layers"]):
            y, on = i*26, q["name"] == s.name
            live = q.get("enabled", True) and not q.get("muted")
            if on:
                c.create_rectangle(0, y, 400, y+25, fill="#2d3b52", outline="")
            c.create_text(13, y+13, text="●" if live else "○", fill=ACCENT if live else "#59657c", font=SMALL)
            c.create_rectangle(26, y+7, 36, y+18, fill=q["colors"][len(q["colors"])//2], outline="")
            c.create_text(43, y+13, text=q["name"][:19], anchor="w", fill=INK if live else "#6d7a92", font=FONT)
        c.config(scrollregion=(0, 0, 196, len(d["layers"])*26))

    def click(s, e):
        layers = s.desk.design["layers"]
        i = int(s.list.canvasy(e.y)//26)
        if not 0 <= i < len(layers):
            return
        name = layers[i]["name"]
        if e.x < 24:
            q = layers[i]
            s.edit(lambda d: stack.put(d, name, "muted", None if q.get("muted") else True), name)
        else:
            s.desk.layer.set(name)
            s.desk.locate()
            s.desk.refresh()

    def rename(s):
        old = s.name
        box = tk.Toplevel(s, bg=BG, padx=14, pady=12)
        box.title("名前を変える")
        e = tk.Entry(box, font=FONT, width=26)
        e.insert(0, old)
        e.pack(side="left", padx=(0, 6))
        e.focus_set()
        def done(_=None):
            new = e.get().strip()
            box.destroy()
            if new and new != old:
                s.edit(lambda d: stack.rename(d, old, new), new)
        e.bind("<Return>", done)
        button(box, "変える", done, True).pack(side="left")

    def delete(s):
        name, all_ = s.name, [q["name"] for q in s.desk.design["layers"]]
        i = all_.index(name)
        s.edit(lambda d: stack.delete(d, name), (all_[i+1:]+all_[:i][::-1] or [None])[0], f"{name} を消しました。「戻す」で戻ります")

    def move(s, step):
        name = s.name
        s.edit(lambda d: stack.move(d, name, step), name)

    # ---- 変更の入口。設計は必ず stack / recipes を通し、値の誤りは状態の行に出す
    def edit(s, fn, select=None, note="", merge=None):
        if not s.desk.apply():
            return False
        try:
            d = fn(s.desk.design)
        except ValueError as e:
            s.desk.status.set(str(e))
            s.key = None                                 # 書けなかった値を、画面から今の値へ戻す
            s.sync()
            return False
        s.desk.commit(d, select, note, merge)
        return True

    def put(s, path, value, live):
        """つまみは動かしている間も反映し、取り消しは1回の操作でまとめる"""
        name = s.name
        if s.wait:
            s.after_cancel(s.wait[0])
        def go():
            s.wait = None
            s.edit(lambda d: stack.put(d, name, path, value), name, merge=(name, path) if live else None)
        if live:
            s.wait = (s.after(45, go), go)
        else:
            go()

    def flush(s):
        """待っているつまみの値を、すぐ書き込む"""
        if s.wait:
            s.after_cancel(s.wait[0])
            s.wait[1]()

    # ---- 部品の積み重ね
    def sync(s):
        q = s.layer
        if q is None or s.key == (id(s.desk.design), s.name):
            return
        s.key = (id(s.desk.design), s.name)
        s.names()
        rows = stack.view(q, s.desk.design)
        shape = (q["name"], q["type"], tuple((r["id"], tuple(isinstance(f["value"], list) and len(f["value"]) if f["widget"] in ("vec", "pair", "range") else
                                                             isinstance(f["value"], list) for f in r["fields"])) for r in rows))
        if shape != s.shape:
            s.shape = shape
            s.build(q, rows)
        else:
            for r in rows:
                for f in r["fields"]:
                    w = s.widgets.get(f["path"])
                    if w:
                        w(f["value"])

    KINDS = dict(particles="粒", arc="弧", stroke="線", shell="殻", gas="気体")

    def build(s, q, rows):
        s.widgets = {}
        for w in s.body.winfo_children():
            w.destroy()
        s.title.config(text=f"{q['name']}　{s.KINDS[q['type']]}")
        group = None
        for r in rows:
            if r["group"] != group:
                group = r["group"]
                tk.Label(s.body, text=group, bg=BG, fg=DIM, font=SMALL, anchor="w").pack(fill="x", pady=(6, 1))
            box = tk.Frame(s.body, bg=PANEL)
            box.pack(fill="x", pady=(0, 4))
            key = (q["type"], r["id"])
            head = tk.Frame(box, bg=PANEL)
            head.pack(fill="x")
            inner = tk.Frame(box, bg=PANEL)
            t = tk.Label(head, bg=PANEL, fg=INK, font=("Yu Gothic UI", 10, "bold"), anchor="w", cursor="hand2", padx=8, pady=4)
            t.pack(side="left", fill="x", expand=True)
            def show(inner=inner, t=t, key=key, r=r):
                on = key not in s.closed
                t.config(text=("▾ " if on else "▸ ")+r["title"])
                if on:
                    inner.pack(fill="x", padx=10, pady=(0, 8))
                else:
                    inner.pack_forget()
            t.bind("<Button-1>", lambda e, key=key, show=show: (s.closed.symmetric_difference_update({key}), show()))
            if not r["base"]:
                button(head, "外す", lambda r=r: s.edit(lambda d: stack.remove(d, s.name, r["id"]), s.name, f"「{r['title']}」を外しました。足し直すと値が戻ります"), padx=6, pady=1).pack(side="right", padx=6)
            for f in r["fields"]:
                s.field(inner, f, q)
            show()
        s.view.yview_moveto(0)

    def field(s, parent, f, q):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=1)
        kind, path, v = f["widget"], f["path"], f["value"]
        tall = kind == "curve" and isinstance(v, list)
        label = tk.Label(row, text=f["label"]+(f"（{f['unit']}）" if f["unit"] and kind in ("vec", "pair", "range") else ""), bg=PANEL, fg=INK if f["written"] else DIM, font=SMALL, width=17, anchor="w")
        label.pack(side="top" if tall else "left", anchor="w")
        put = lambda value, live=False: s.put(path, value, live)
        menu = lambda e: s.context(e, f)
        mac_tk.right(label, menu)
        if kind in ("num", "int"):
            w = Bar(row, f["lo"], f["hi"], v, put, kind == "int", f["unit"], menu=menu)
            w.pack(side="left", fill="x", expand=True)
            s.widgets[path] = w.set
        elif kind in ("vec", "pair", "range") and (v is None or isinstance(v, list)):
            n = 3 if kind == "vec" else 2
            now, bars = list(v or [0]*n), []
            def change(i, x, live, now=now):
                now[i] = x
                if kind == "range" and now[0] > now[1]:      # 最小と最大は追い越さない
                    now[1-i] = x
                    bars[1-i].set(x)
                put(list(now), live)
            for i in range(n):
                w = Bar(row, f["lo"], f["hi"], now[i], lambda x, live, i=i: change(i, x, live), width=60, menu=menu)
                w.pack(side="left", fill="x", expand=True, padx=(0, 2))
                bars.append(w)
            def again(x, now=now, bars=bars):
                now[:] = x or [0]*n
                for b, y in zip(bars, now):
                    b.set(y)
            s.widgets[path] = again
        elif kind == "curve" and isinstance(v, list):
            w = Curve(row, f["lo"], f["hi"], 1. if f["time"] == "life" else q.get("life", 1.), v, put)
            w.pack(fill="x", expand=True)
            tk.Label(row, text="0 — 一生の割合 — 1" if f["time"] == "life" else f"0 — 秒 — {short(float(q.get('life', 1.)))}", bg=PANEL, fg="#6d7a92", font=("Yu Gothic UI", 8)).pack(side="left")
            if path in ("material.gain", "material.erode"):
                button(row, "一定の値にする", lambda: put(v[0][1]), pady=0).pack(side="right")
            s.widgets[path] = lambda x, w=w: w.set(x, 1. if f["time"] == "life" else (s.layer or q).get("life", 1.))
        elif kind == "curve":
            w = Bar(row, f["lo"], f["hi"], v, put, menu=menu)
            w.pack(side="left", fill="x", expand=True)
            end = 1. if f["time"] == "life" else q.get("life", 1.)
            button(row, "曲線", lambda: put([[0, w.v or 0], [round(end, 3), w.v or 0]]), pady=0).pack(side="left", padx=(4, 0))
            s.widgets[path] = w.set
        elif kind == "gradient":
            w = Ramp(row, v, put)
            w.pack(side="left", fill="x", expand=True)
            s.widgets[path] = w.set
        elif kind == "stops":
            w = Stops(row, v, put)
            w.pack(side="left", fill="x", expand=True)
            s.widgets[path] = w.set
        elif kind == "color":
            w = tk.Canvas(row, width=60, height=20, bg=v or "#444444", highlightthickness=1, highlightbackground="#5a667e", cursor="hand2")
            w.pack(side="left")
            w.bind("<Button-1>", lambda e: (lambda c: c and put(c))(colorchooser.askcolor(w.cget("bg"), parent=s)[1]))
            s.widgets[path] = lambda x, w=w: w.config(bg=x or "#444444")
        elif kind == "choice":
            w = ttk.Combobox(row, state="readonly", values=f["choices"], width=14)
            w.set(v)
            w.pack(side="left")
            w.bind("<<ComboboxSelected>>", lambda e: put(w.get()))
            mac_tk.still(w)
            s.widgets[path] = w.set
        elif kind == "flag":
            number = isinstance(f["value"], (int, float)) and not isinstance(f["value"], bool)
            on = tk.BooleanVar(value=bool(v))
            tk.Checkbutton(row, variable=on, bg=PANEL, activebackground=PANEL, selectcolor=ROW, fg=ACCENT, command=lambda: put(int(on.get()) if number else on.get())).pack(side="left")
            s.widgets[path] = lambda x, on=on: on.set(bool(x))
        else:                                            # 並びの長い値は、JSON で1行に
            w = tk.Entry(row, bg=ROW, fg=INK, insertbackground=ACCENT, relief="flat", font=("Consolas", 10))
            text = lambda x: "" if x is None else json.dumps(x, ensure_ascii=False)
            w.insert(0, text(v))
            w.pack(side="left", fill="x", expand=True, ipady=2)
            def write(_):
                try:
                    put(json.loads(w.get()))
                except ValueError:
                    s.desk.status.set(f"{f['label']} は JSON で書いてください。例 {text(f['value'])[:80]}")
            w.bind("<Return>", write)
            def again(x, w=w):
                w.delete(0, "end")
                w.insert(0, text(x))
            s.widgets[path] = again

    def context(s, e, f):
        name, path = s.name, f["path"]
        m = tk.Menu(s, tearoff=False)
        m.add_command(label="書かずに既定の値へ戻す", command=lambda: s.edit(lambda d: stack.put(d, name, path, None), name))
        m.add_command(label="調整の一覧に出す", command=lambda: s.publish(f))
        m.tk_popup(e.x_root, e.y_root)

    def publish(s, f):
        """使う人が触る項目として、作品の controls に書く。左下の「調整」と --adjust から、この名前で動かせる"""
        name, path = s.name, f["path"]
        def add(d):
            from copy import deepcopy
            from . import validate
            title = f"{name}の{f['label']}"
            q = stack.layer(d, name)
            d = deepcopy(d) if stack.get(q, path) is not None else stack.put(d, name, path, f["value"])
            d["controls"] = [r for r in d.get("controls", []) if r["name"] != title]+[dict(name=title, targets=[dict(layer=name, field=path)], unit=f["unit"])]
            return validate(d)
        s.edit(add, name, f"「{name}の{f['label']}」を調整の一覧に出しました")

    def menu(s):
        m = tk.Menu(s, tearoff=False, font=FONT)
        group = None
        for r in stack.addable(s.layer, s.desk.design):
            if r["group"] != group:
                if group:
                    m.add_separator()
                group = r["group"]
                m.add_command(label=group, state="disabled")
            m.add_command(label="　"+r["title"]+(f"　　{r['why']}" if r["why"] else ""), state="disabled" if r["why"] else "normal",
                          command=lambda r=r: s.edit(lambda d: stack.add(d, s.name, r["id"]), s.name, f"「{r['title']}」を足しました"))
        m.tk_popup(s.plus.winfo_rootx(), s.plus.winfo_rooty()+s.plus.winfo_height())

    # ---- ひな形の棚
    def recipes(s):
        if getattr(s, "shelf", None) and s.shelf.winfo_exists():
            s.shelf.lift()
            return
        s.shelf = box = tk.Toplevel(s, bg=BG, padx=16, pady=14)
        box.title("ひな形から足す")
        top = tk.Frame(box, bg=BG)
        top.pack(fill="x", pady=(0, 10))
        color, now, grade, shade = tk.StringVar(value="ひな形の色"), tk.BooleanVar(), tk.StringVar(value="標準"), tk.StringVar(value="おまかせ")
        look = tk.StringVar(value=finish.LOOKS[0])
        k = dict(size=1., amount=1.)
        tk.Label(top, text="色", bg=BG, fg=DIM, font=SMALL).pack(side="left")
        ttk.Combobox(top, textvariable=color, values=["ひな形の色", *recipes.HUES], width=11).pack(side="left", padx=(4, 12))
        for key, text in (("size", "大きさ"), ("amount", "量")):
            tk.Label(top, text=text, bg=BG, fg=DIM, font=SMALL).pack(side="left")
            w = Bar(top, .2, 4, 1., None, unit="倍", width=110)
            w.fn = lambda v, live, key=key, w=w: (k.update({key: v}), w.set(v))
            w.pack(side="left", padx=(4, 12))
        tk.Label(top, text="仕上げ", bg=BG, fg=DIM, font=SMALL).pack(side="left")
        ttk.Combobox(top, textvariable=grade, values=["なし", *finish.GRADES], width=7, state="readonly").pack(side="left", padx=(4, 12))
        tk.Label(top, text="影", bg=BG, fg=DIM, font=SMALL).pack(side="left")     # 光の後ろに敷く影。おまかせは、闇だけ黒
        ttk.Combobox(top, textvariable=shade, values=["おまかせ", *finish.SHADES], width=7, state="readonly").pack(side="left", padx=(4, 12))
        tk.Label(top, text="質感", bg=BG, fg=DIM, font=SMALL).pack(side="left")
        ttk.Combobox(top, textvariable=look, values=finish.LOOKS, width=7, state="readonly").pack(side="left", padx=(4, 12))
        tk.Label(top, text="立体", bg=BG, fg=DIM, font=SMALL).pack(side="left")     # 「〜立体」のひな形で使う自作モデル
        own, any_, pick = tk.StringVar(value="おまかせ"), "おまかせ", "ファイルを選ぶ…"
        w = ttk.Combobox(top, textvariable=own, values=[any_, *solid.names(), pick], width=11, state="readonly")
        w.pack(side="left", padx=(4, 12))
        def browse(_):
            if own.get() == pick:
                path = filedialog.askopenfilename(parent=box, title="モデルの設計を選ぶ", filetypes=[("モデルの設計", "*.json")])
                own.set(path or any_)
        w.bind("<<ComboboxSelected>>", browse)
        tk.Label(top, text="素材", bg=BG, fg=DIM, font=SMALL).pack(side="left")     # 立体の質感。細かい値は「素材の質感」の部品で変える
        stuff = tk.StringVar(value="そのまま")
        ttk.Combobox(top, textvariable=stuff, values=list(solid.FINISH), width=9, state="readonly").pack(side="left", padx=(4, 12))
        tk.Checkbutton(top, text="今の時刻から", variable=now, bg=BG, fg=INK, selectcolor=PANEL, activebackground=BG, activeforeground=ACCENT, font=SMALL).pack(side="left")
        grid = tk.Frame(box, bg=BG)
        grid.pack()
        for i, (t, r) in enumerate(recipes.BOOK.items()):
            cell = tk.Frame(grid, bg=PANEL, padx=9, pady=6, cursor="hand2")
            cell.grid(row=i//5, column=i % 5, padx=3, pady=3, sticky="nsew")
            line = tk.Frame(cell, bg=PANEL)
            line.pack(anchor="w")
            tk.Label(line, text="■", bg=PANEL, fg=recipes.HUES[r["color"]], font=FONT).pack(side="left")
            tk.Label(line, text=t+("　★" if t in finish.HERO else ""), bg=PANEL, fg=INK, font=("Yu Gothic UI", 10, "bold")).pack(side="left")
            tk.Label(cell, text=r["note"], bg=PANEL, fg=DIM, font=("Yu Gothic UI", 8), wraplength=150, justify="left").pack(anchor="w")
            def put(_, t=t):
                c = color.get().strip()
                s.use(t, **k, **(dict(grade=grade.get()) if t in finish.HERO else {}), **(dict(solid=own.get()) if t.endswith("立体") and own.get() != any_ else {}), **(dict(stuff=stuff.get()) if t.endswith("立体") and stuff.get() != "そのまま" else {}), look=look.get(), shade=None if shade.get() == "おまかせ" else shade.get(), color=None if c in ("", "ひな形の色") else c, start=round(s.desk.frame.get()/s.desk.design["fps"], 3) if now.get() else 0.)
            for w in (cell, line, *cell.winfo_children(), *line.winfo_children()):
                w.bind("<Button-1>", put)

    def guide(s):
        """VX38 作り方と演出の参考。ひな形はその場で足せて、カットへ書く演出は写し取れる"""
        from . import guide
        if getattr(s, "book", None) and s.book.winfo_exists():
            s.book.lift()
            return
        b = guide.book()
        s.book = box = tk.Toplevel(s, bg=BG, padx=16, pady=14)
        box.title("作り方と演出のガイド")
        tk.Label(box, text=b["note"], bg=BG, fg=ACCENT, font=SMALL, wraplength=860, justify="left").pack(anchor="w", pady=(0, 8))
        tk.Label(box, text="探す（例：追尾、金田光り、溜める）", bg=BG, fg=DIM, font=SMALL).pack(anchor="w")
        word = tk.StringVar()
        e = tk.Entry(box, textvariable=word, bg=PANEL, fg=INK, insertbackground=INK, relief="flat", font=FONT)
        e.pack(fill="x", pady=(0, 8), ipady=4)
        body = tk.Frame(box, bg=BG)
        body.pack(fill="both", expand=True)
        rows = tk.Listbox(body, width=30, height=26, bg=PANEL, fg=INK, selectbackground=ACCENT, selectforeground=BG, relief="flat", highlightthickness=0, activestyle="none", exportselection=False, font=FONT)
        rows.pack(side="left", fill="y", padx=(0, 12))
        page = tk.Frame(body, bg=BG, width=580, height=520)
        page.pack(side="left", fill="both", expand=True)
        page.pack_propagate(False)
        shown = []
        def text(t, fg=INK, font=FONT, pad=0):
            tk.Label(page, text=t, bg=BG, fg=fg, font=font, wraplength=560, justify="left").pack(anchor="w", pady=(pad, 0))
        def copy(t):
            box.clipboard_clear()
            box.clipboard_append(t)
            s.desk.status.set("写しました。作品の JSON に貼れます")
        def compose(words):
            from .compose import assemble, prompt
            made = assemble(prompt(words))["layers"]
            s.edit(lambda d: recipes.fit(stack.insert(d, made)[0]), None, f"「{words}」を足しました")
        def show(_=None):
            if not rows.curselection() or shown[rows.curselection()[0]] is None:
                return
            q = shown[rows.curselection()[0]]
            for w in page.winfo_children():
                w.destroy()
            text(q["title"], ACCENT, ("Yu Gothic UI", 13, "bold"))
            text(q["what"], pad=4)
            if "steps" in q:
                for x in q["steps"]:
                    text("　".join(filter(None, (x["step"], "・".join(x["use"]), x["note"]))), DIM, SMALL, 6)
                button(page, "この組み立てを足してみる", lambda: compose(q["prompt"]), True).pack(anchor="w", pady=(10, 0))
            else:
                text("向いている場面："+q["when"], DIM, SMALL, 4)
                for m in q["make"]:
                    row = tk.Frame(page, bg=BG)
                    row.pack(anchor="w", fill="x", pady=(8, 0))
                    if m["do"] == "add":
                        title, k = recipes.read_row(m["value"])
                        button(row, f"「{title}」を足す", lambda title=title, k=k: s.use(title, **k), True).pack(side="left")
                    elif m["do"] == "prompt":
                        button(row, f"「{m['value']}」を足す", lambda t=m["value"]: compose(t), True).pack(side="left")
                    elif m["do"] in ("fx", "place"):
                        button(row, guide.DO[m["do"]]+"：写す", lambda m=m: copy(guide.command(m))).pack(side="left")
                    elif m["do"] == "module":
                        button(row, f"いまの層に「{stack.BY_ID[m['value']].title}」を付ける", lambda m=m: s.edit(lambda d: stack.add(d, s.name, m["value"]), s.name)).pack(side="left")
                    else:
                        tk.Label(row, text=m["value"], bg=BG, fg=INK, font=SMALL, wraplength=540, justify="left").pack(side="left")
                    if m.get("note"):
                        tk.Label(row, text="　"+m["note"], bg=BG, fg=DIM, font=SMALL, wraplength=320, justify="left").pack(side="left")
            text("変え方", ACCENT, SMALL, 14)
            for v in q.get("vary") or q["change"]:
                text("・"+v, INK, SMALL, 3)
        def fill(*_):
            found = guide.find(word.get())
            titles = None if "groups" in found else {q["title"] for k in ("flows", "entries") for q in found[k]}
            shown.clear()
            rows.delete(0, "end")
            for head, items in (("組み立ての例", b["flows"]), *((g, [q for q in b["entries"] if q["group"] == g]) for g in dict.fromkeys(q["group"] for q in b["entries"]))):
                items = [q for q in items if titles is None or q["title"] in titles]
                if items:
                    for t, q in ((f"― {head}", None), *(("　"+q["title"], q) for q in items)):
                        shown.append(q)
                        rows.insert("end", t)
                        if q is None:
                            rows.itemconfig("end", foreground=DIM)
            at = next((i for i, q in enumerate(shown) if q), None)
            if at is not None:
                rows.selection_set(at)
                show()
        word.trace_add("write", fill)
        rows.bind("<<ListboxSelect>>", show)
        fill()
        s.book.page, s.book.rows, s.book.word, s.book.shown = page, rows, word, shown      # 試験から使う

    def use(s, title, **k):
        names = []
        def add(d):
            d2, new = stack.insert(d, recipes.make(title, **k))
            names.extend(new)
            if any("role" in q for q in d2["layers"]):
                d2.setdefault("light", dict(finish.LIGHT))
            return recipes.fit(d2)
        if s.edit(add, None, ""):
            s.desk.layer.set(names[0])
            s.desk.refresh()
            s.desk.status.set(f"「{title}」を {len(names)} 層で足しました")
