# Copyright (c) 2026 Lida
"""UV、関節位置、頂点の重みを別の設計で試し、最後に1回だけ履歴へ追加する。"""
from copy import deepcopy
from io import BytesIO
import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from ..core.coords import m_to_mm, mm_to_m
from .scene import texture
try:
    from ..ui import theme as T
    from ..ui.widgets import HaloButton, ViewportFrame
except ImportError:
    T = None
    HaloButton = ViewportFrame = None

SIZE, EDGE = 392, 18


def weight_at(part, i, bone):
    if "bone" in part:
        return float(bone == part["bone"])
    values = part.get("weights", {})
    total = sum(row[i] for row in values.values())
    return values[bone][i]/total if bone in values and total else 0.


def set_weight(part, i, bone, value, fallback):
    """同位置のUVスロットのうちweldで明示されたものだけ連動。"""
    if not 0 <= value <= 1:
        raise ValueError("重みは0〜1です")
    n = len(part["vertices"])
    weld = part.get("weld")
    cols = deepcopy(part.get("weights", {}))
    if "bone" in part:
        cols[part["bone"]] = [1.]*n
    cols.setdefault(bone, [0.]*n)
    for k in range(n):
        if k != i and (weld is None or weld[i] != weld[k] or part["vertices"][i] != part["vertices"][k]):
            continue
        remaining = sum(v[k] for name, v in cols.items() if name != bone)
        if not remaining and value < 1:
            if fallback is None or fallback == bone:
                raise ValueError("残りの重みを受け取る別の骨が必要です")
            cols.setdefault(fallback, [0.]*n)[k] = 1.
            remaining = 1.
        for name, col in cols.items():
            col[k] = value if name == bone else col[k]*(1-value)/remaining if remaining else 0.
    part.pop("bone", None)
    part["weights"] = cols


class Inspector:
    def __init__(self, desk):
        self.desk = desk
        self.spec = deepcopy(desk.spec)
        self.part = self.spec["parts"][desk.current]
        self.bones = self.spec.setdefault("bones", {})
        self.n = len(self.part["vertices"])
        face = desk.source_face()
        self.focus = self.part["faces"][face] if face is not None else []
        self.i = self.focus[0] if self.focus else 0
        self.drag = False
        win = self.win = tk.Toplevel(desk.root)
        win.title("UV・骨  │  Model Kit")
        if T is not None:
            T.style_toplevel(win)
        win.transient(desk.root)
        win.resizable(False, False)
        win.grab_set()
        self.message = tk.StringVar(value="変更を確定すると、制作机でまとめて取り消せます。")
        body = ttk.Frame(win, padding=14)
        body.pack()
        left, right = ttk.Frame(body), ttk.Frame(body)
        left.pack(side="left", anchor="n")
        right.pack(side="left", anchor="n", padx=(16,0))
        title_fg = T.HALO if T else "#E2B86B"
        bg_c = T.BG if T else "#0F1115"
        head_l = tk.Frame(left, bg=bg_c) if T else ttk.Frame(left)
        head_l.pack(fill="x", anchor="w")
        if T:
            tk.Label(head_l, text="◆", bg=bg_c, fg=T.CRYSTAL, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 5))
            tk.Label(head_l, text=f"{desk.current}   /   UV   {self.n} 頂点", bg=bg_c, fg=title_fg, font=T.ui_font(10, "bold")).pack(side="left")
        else:
            ttk.Label(head_l, text=f"{desk.current}   /   UV   {self.n} 頂点", style="Title.TLabel").pack(anchor="w")
        if ViewportFrame is not None:
            vp = ViewportFrame(left, bg=T.VOID)
            vp.pack(pady=7)
            self.canvas = tk.Canvas(vp.inner, width=SIZE, height=SIZE, bg=T.VOID, highlightthickness=0)
            self.canvas.pack()
        else:
            self.canvas = tk.Canvas(left, width=SIZE, height=SIZE, highlightthickness=0)
            self.canvas.pack(pady=7)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self,"drag",False))
        ttk.Label(left, text="点をドラッグして移動。同じ場所をクリックすると頂点を順送り。").pack(anchor="w")

        def row(title):
            f = ttk.Frame(right)
            f.pack(fill="x", pady=4)
            if title:
                ttk.Label(f, text=title, width=9).pack(side="left")
            return f

        def entry(f, width=9):
            e = ttk.Entry(f, width=width)
            e.pack(side="left", padx=2)
            return e

        def button(f, title, callback, primary=False):
            if HaloButton is not None:
                HaloButton(f, text=title, command=lambda: self.attempt(callback),
                           variant="primary" if primary else "normal",
                           padx=9, pady=4, parent_bg=T.BG).pack(side="left", padx=2)
            else:
                ttk.Button(f, text=title, command=lambda: self.attempt(callback),
                           style="Go.TButton" if primary else "TButton").pack(side="left", padx=2)

        def section_head(parent, text):
            if T:
                h = tk.Frame(parent, bg=bg_c)
                h.pack(fill="x", anchor="w", pady=(2, 3))
                tk.Label(h, text="◆", bg=bg_c, fg=T.CRYSTAL, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 5))
                tk.Label(h, text=text, bg=bg_c, fg=title_fg, font=T.ui_font(10, "bold")).pack(side="left")
            else:
                ttk.Label(parent, text=text, style="Title.TLabel").pack(anchor="w")

        section_head(right, "元の頂点とUV")
        self.layer = ttk.Combobox(row("UVセット"), values=["uv", *[f"uv{i}" for i in range(1,8)]],
                                  width=8, state="readonly")
        self.layer.pack(side="left")
        self.layer.current(0)
        self.layer.bind("<<ComboboxSelected>>", lambda e:self.attempt(self.change_layer))
        bar = row("頂点番号")
        self.index = entry(bar)
        button(bar, "選択", lambda: self.select(int(self.index.get())))
        button(bar, "平面投影", self.project)
        f = row("U / V")
        self.uv = [entry(f) for _ in range(2)]
        button(f, "UV設定", self.set_uv)
        ttk.Separator(right).pack(fill="x", pady=9)
        section_head(right, "関節とウェイト")
        self.bone = ttk.Combobox(row("対象の骨"), state="readonly", width=26)
        self.bone.pack(side="left")
        self.bone.bind("<<ComboboxSelected>>", lambda e:self.show_bone())
        self.parent = tk.StringVar()
        ttk.Label(right, textvariable=self.parent).pack(anchor="w")
        f = row("XYZ mm")
        self.xyz = [entry(f) for _ in range(3)]
        f = row("重み")
        self.weight = entry(f)
        button(f, "重み設定", self.set_weight)
        button(f, "関節移動", self.position)
        f = row("新しい骨")
        self.new_name = entry(f, 14)
        button(f, "子を追加", self.add_bone)
        ttk.Label(right, text="追加時の位置はXYZ欄を使用。最初の骨は根に設定。\n重みの残りは他の骨の比率を保って配分。").pack(anchor="w", pady=6)
        f = row("")
        button(f, "変更を確定", self.apply, True)
        button(f, "キャンセル", win.destroy)
        ttk.Label(win, textvariable=self.message, wraplength=720, padding=10,
                  foreground=T.RIM if T else "#B8D0F5").pack(anchor="w")
        self.bone["values"] = list(self.bones)
        if self.bones:
            self.bone.set(self.part.get("bone") or next(iter(self.part.get("weights", self.bones))))
        name = self.part["materials"][face if face is not None else 0]
        self.mat, self.folder = self.spec["palette"][name], desk.path.parent
        self.change_layer()
        self.show_bone()

    def change_layer(self):
        from .maps import channels, uv_name
        self.key = self.layer.get()
        self.background = Image.new("RGB", (SIZE, SIZE), T.VOID if T else "#090A0D")
        for _, ref in channels(self.mat):
            if self.key == uv_name(ref.get("uv",0)):
                raw, _ = texture(ref["image"], self.folder)
                with Image.open(BytesIO(raw)) as im:
                    self.background.paste(im.convert("RGB").resize((SIZE-2*EDGE,)*2), (EDGE,EDGE))
                break
        self.select(self.i)

    def attempt(self, fn):
        try:
            fn()
        except (ValueError, TypeError, ArithmeticError, OSError, RuntimeError) as e:
            self.message.set(str(e)[:190])

    @staticmethod
    def fill(field, value):
        field.delete(0, "end")
        field.insert(0, f"{value:.9g}")

    def select(self, i):
        if not 0 <= i < self.n:
            raise ValueError(f"番号は0〜{self.n-1}です")
        self.i = i
        self.fill(self.index, i)
        self.fill(self.weight, weight_at(self.part, i, self.bone.get()))
        for e, x in zip(self.uv, self.part[self.key][i] if self.key in self.part else (0,0)):
            self.fill(e, x)
        self.draw()

    def draw(self):
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((EDGE, EDGE, SIZE-EDGE, SIZE-EDGE), outline=T.BORDER_HI if T else "#3D4454")
        if self.key in self.part:
            self.points = EDGE+np.asarray(self.part[self.key])*(SIZE-2*EDGE)
            for face in self.part["faces"]:
                draw.line([tuple(self.points[k]) for k in (*face, face[0])], T.RIM if T else "#B8D0F5", 1)
            for i, (x,y) in enumerate(self.points):
                draw.ellipse((x-3,y-3,x+3,y+3), fill=(T.HALO if T else "#E2B86B") if i in self.focus else (T.RAISED if T else "#1E222C"))
            x,y = self.points[self.i]
            draw.ellipse((x-6,y-6,x+6,y+6), fill=T.WARN if T else "#E59A54", outline=T.INK if T else "#EDF0F5", width=2)
        self.image = ImageTk.PhotoImage(image, master=self.win)
        self.canvas.delete("all")
        self.canvas.create_image(0,0,image=self.image,anchor="nw")
        if self.key not in self.part:
            self.canvas.create_text(SIZE/2,SIZE/2,fill="white",text="UVなし   /   平面投影で作成できます")

    def pick(self, event):
        self.drag = False
        if self.key not in self.part:
            return
        d = np.linalg.norm(self.points-[event.x,event.y], axis=1)
        if d.min() <= 10:
            ids = np.flatnonzero(np.isclose(d, d.min())).tolist()
            self.select(ids[(ids.index(self.i)+1)%len(ids)] if self.i in ids else ids[0])
            self.drag = True

    def move(self, event):
        if self.drag:
            self.part[self.key][self.i] = ((np.array([event.x,event.y])-EDGE)/(SIZE-2*EDGE)).tolist()
            self.select(self.i)

    def project(self):
        vertices = np.array(self.part["vertices"])
        dims = np.argsort(-np.ptp(vertices,axis=0),kind="stable")[:2]
        v = vertices[:,dims]
        self.part[self.key] = ((v-v.min(0))/np.maximum(1e-12,np.ptp(v,axis=0))).tolist()
        self.select(self.i)
        self.message.set("部品全体を面積の大きい座標平面に投影しました")

    def set_uv(self):
        if self.key not in self.part:
            raise ValueError("先に平面投影でUVを作成してください")
        uv = [float(e.get()) for e in self.uv]
        if not np.isfinite(uv).all():
            raise ValueError("UVには有限値を指定してください")
        self.part[self.key][self.i] = uv
        self.select(self.i)
        self.message.set(f"頂点 {self.i} のUVを設定しました")

    def show_bone(self):
        bone = self.bones.get(self.bone.get(), {})
        self.parent.set("親   /   "+(bone.get("parent") or "なし"))
        for e, x in zip(self.xyz, m_to_mm(bone.get("position",[0,0,0]))):
            self.fill(e,x)
        self.fill(self.weight, weight_at(self.part, self.i, self.bone.get()))

    def point(self):
        pos = mm_to_m([float(e.get()) for e in self.xyz])
        if not np.isfinite(pos).all():
            raise ValueError("座標には有限値を指定してください")
        return pos.tolist()

    def position(self):
        key = self.bone.get()
        if key not in self.bones:
            raise ValueError("骨を選んでください")
        self.bones[key]["position"] = self.point()
        self.message.set(f"{key} の関節位置を変更しました")

    def add_bone(self):
        name = self.new_name.get().strip()
        if not name or name in self.bones:
            raise ValueError("重複しない骨名を指定してください")
        bone = dict(position=self.point())
        if self.bones:
            bone["parent"] = self.bone.get()
        else:
            for part in self.spec["parts"].values():
                part["bone"] = name
        self.bones[name] = bone
        self.bone["values"] = list(self.bones)
        self.bone.set(name)
        self.show_bone()
        self.message.set(f"{name} を追加しました")

    def set_weight(self):
        name = self.bone.get()
        if name not in self.bones:
            raise ValueError("骨を選んでください")
        other = self.bones[name].get("parent") or next((k for k in self.bones if k != name),None)
        set_weight(self.part,self.i,name,float(self.weight.get()),other)
        self.show_bone()
        self.message.set(f"頂点 {self.i} の {name} の重みを設定しました")

    def apply(self):
        self.desk.commit(self.spec)
        self.win.destroy()
