# Copyright (c) 2026 Lida
"""場面配置の作業窓。描画と面への光線はエンジン、操作部はTk。"""
import math
import time
from copy import copy
from pathlib import Path

import numpy as np
from .core import mac_tk
from .core.geom import Tree, unit
from .core.render import Renderer, orbit, perspective
from .i18n import t as _t
from .layout import angle, pose
from .stage import ground_color
from .world.mesh import rotz
from .world.items import KIND


class View:
    def __init__(self, editor):
        self.ed = editor
        self.renderer = Renderer()
        self.yaw, self.pitch, self.distance = 22., 19., 8.
        self.target = np.array([0., 0., 1.])
        self.size = (960, 540)
        self.clay = False
        self.reset()

    def reset(self):
        self.renderer.clear()
        w = self.ed.world
        self.parts, self.trees, self.spans, self.bounds = {}, {}, {}, {}
        self.ground = ground_color(w)
        for p in w.parts:
            self.renderer.add(p)
            self.parts[p.name] = p
        for key, o in self.ed.objects.items():
            for n, a, b in o["spans"]:
                self.spans.setdefault(n, []).append((a, b, key))
        for p in w.parts:
            if len(p.T) and (p.name in self.spans or p.name in ("world.ground", "world.stairs", "world.paving")):
                self.bounds[p.name] = p.V.min(0), p.V.max(0)
        if self.ed.time is not None: self.seek(self.ed.time)

    def seek(self, t):
        self.ed.seek(t)
        w = self.ed.world
        if t is None:
            if w.tracked: w.lights = list(w.rest_lights)
            self.reset()
        elif w.tracked:
            for name, V in w.update(t).items():
                p = copy(w.track_parts[name])
                self.renderer.add(p, V=V)
                p.V = V
                self.parts[name] = p
                self.trees.pop(name, None)
                if name in self.bounds: self.bounds[name] = V.min(0), V.max(0)

    def vertices(self, key):
        return np.concatenate([self.parts[n].V[a:b] for n, a, b in self.ed.objects[key]["spans"]])

    def focus(self, all_objects=False):
        keys = list(self.ed.objects)
        if not all_objects and self.ed.selected: keys = [self.ed.selected]
        if not keys: return
        V = np.concatenate([self.vertices(key) for key in keys])
        self.target = (V.min(0) + V.max(0)) / 2
        self.distance = max(.25, float(np.linalg.norm(V - self.target, axis=1).max()) * 3.6)

    def matrices(self):
        eye, view = orbit(self.target, self.yaw, self.pitch, self.distance)
        return eye, view, perspective(40, self.size[0] / self.size[1])

    def project(self, points):
        _, v, p = self.matrices()
        m = p @ v
        q = np.asarray(points) @ m[:, :3].T + m[:, 3]
        uv = q[..., :2] / np.maximum(q[..., 3:], 1e-9)
        return (.5 + uv * [.5, -.5]) * self.size

    def ray(self, xy):
        eye, v, p = self.matrices()
        u, w = (np.asarray(xy) / self.size - .5) * [2, -2]
        return eye, unit(v[:3, :3].T @ [u / p[0, 0], w / p[1, 1], -1]) + 0.

    def pick(self, xy):
        """最も近い三角の点番号から、まとめて描いた物も1個に戻す。"""
        eye, d = self.ray(xy)
        near, key = np.inf, None
        for n, (lo, hi) in self.bounds.items():
            a, b = (np.stack([lo, hi]) - eye) / np.where(d == 0, 1e-20, d)
            if max(np.minimum(a, b).max(), 0.) > min(np.maximum(a, b).min(), near): continue
            p = self.parts[n]
            if n not in self.trees: self.trees[n] = Tree(p.V, p.T)
            dist, index = self.trees[n].ray(eye, d)
            if index < 0 or dist >= near: continue
            vertex = p.T[int(index), 0]
            near = float(dist)
            key = next((k for a, b, k in self.spans.get(n, ()) if a <= vertex < b), None)
        return key

    def drag(self, mode, start, end):
        dx, dy = np.asarray(end) - start
        o = self.ed.current
        if mode == "R":
            d = o["turn"] + float(dx)*.5
            return dict(turn=d if self.ed.time is not None else angle(d))
        if mode == "S": return dict(scale=float(np.clip(o["scale"] * math.exp(np.clip((dx-dy)/160, -8, 8)), .01, 40)))
        if mode == "Z":
            dz = -dy * self.distance * 2 * math.tan(math.radians(20)) / self.size[1]
            return dict(lift=float(np.clip(o["lift"] + dz, -600, 600)))
        # 水平面でのマウスの移動量。視線が水平に近いときは画面の右・奥方向を使う。
        origin, a = self.ray(start)
        _, b = self.ray(end)
        z = o["z"]
        if max(a[2], b[2]) < -.04 and origin[2] > z:
            delta = (b[:2] / b[2] - a[:2] / a[2]) * (z - origin[2])
        else:
            delta = rotz(self.yaw)[:2, :2] @ [dx, -dy] * self.distance * .728 / self.size[1]
        return dict(at=np.clip([o["x"], o["y"]] + delta, -600, 600).tolist())

    def preview(self, fields):
        o = self.ed.current
        q = pose(o) | fields
        x, y = q["at"]
        z = o["z"] + q["lift"] - o["lift"]
        if "at" in fields:
            ground = self.ed.world.ground
            z += float(ground.surface(x, y) - ground.surface(o["x"], o["y"]))
        matrix = rotz(q["turn"] - o["turn"]).T * (q["scale"] / o["scale"])
        points = []
        for n, a, b in o["spans"]:
            part = self.parts[n]
            V = part.V.copy()
            V[a:b] = (V[a:b] - [o["x"], o["y"], o["z"]]) @ matrix + [x, y, z]
            source = self.ed.world.track_parts[n] if self.ed.world.tracked else part
            self.renderer.add(source, V=V)
            points.append(V[a:b])
        return np.concatenate(points)

    def draw(self, size):
        self.size = size
        _, v, p = self.matrices()
        w, look = self.ed.world, self.ed.look
        if self.clay: look = dict(look, preset="clay")
        return self.renderer.frame(v, p, w.sky, look, size, ss=1, focus=self.target,
                                   head=self.target, radius=max(1., self.distance*.5), lamps=w.lights,
                                   world_dim=w.tint, ground=self.ground, vignette=0.)


class Panel:
    def __init__(self, root, ed):
        import tkinter as tk
        self.root, self.ed, self.view = root, ed, View(ed)
        self.view.focus()
        self.dragging = self.camera = self.pending = None
        self.mode, self.fields = "G", {}
        root.title(f"Scene Layout  │  {ed.path.name}  │  LidaHaloEngine")
        root.geometry("1200x760")
        root.minsize(920, 620)
        from .ui import theme as T
        from .ui.widgets import HaloButton, HaloSection, HaloSegment, ViewportFrame, telemetry_pill
        T.apply(root)
        bg, fg, muted, gold = T.SURFACE, T.INK, T.INK_DIM, T.HALO
        self._t = T
        def button(parent, text, action, icon=None, variant="normal", padx=9, pady=4, **kw):
            v = variant
            if kw.get("bg") == gold:
                v = "active"
            kw.pop("bg", None)
            kw.pop("fg", None)
            return HaloButton(parent, text=text, command=action, variant=v, icon=icon,
                              padx=padx, pady=pady, **kw)
        def label(parent, text, **kw):
            return tk.Label(parent, text=text, bg=parent["bg"], fg=kw.pop("fg", muted), anchor="w", **kw)
        def _top_actions(rbar):
            self.undo_button = button(rbar, _t("戻す", "Undo"), self.history, icon="undo", padx=8, pady=3)
            self.undo_button.pack(side="left", padx=2)
            self.redo_button = button(rbar, _t("やり直す", "Redo"), lambda: self.history(True), icon="redo", padx=8, pady=3)
            self.redo_button.pack(side="left", padx=2)
            self.save_button = button(rbar, _t("保存  Ctrl+S", "Save  Ctrl+S"), self.save, icon="save", padx=11, pady=3)
            self.save_button.pack(side="left", padx=(4, 0))
        hdr = T.header(root, "SCENE  LAYOUT", subtitle_text=ed.path.name,
                       right_builder=_top_actions, compact=True)
        T.license_bar(hdr, pack=True)
        hdr.pack(fill="x")
        top = tk.Frame(root, bg=T.BG, padx=12, pady=6)
        top.pack(fill="x")
        seg_tr = HaloSegment(top)
        seg_tr.pack(side="left")
        self.buttons = {}
        for k, text, ic in [("G", _t("移動 G", "Move G"), "move"), ("Z", _t("高さ Z", "Lift Z"), "lift"), ("R", _t("回転 R", "Rotate R"), "rotate"), ("S", _t("拡縮 S", "Scale S"), "scale")]:
            b = seg_tr.add(text, lambda k=k: self.tool(k), icon=ic, active=(k == "G"), padx=9, pady=3)
            self.buttons[k] = b
        from .land_panel import LandPanel
        self.land=LandPanel(self,button,label)
        tk.Frame(root, bg=T.BORDER, height=1).pack(fill="x")
        status_wrap, self.status = T.status_bar(root, padx=12, pady=5)
        status_wrap.pack(fill="x", side="bottom")
        self.playing = None
        bar = tk.Frame(root, bg=bg, padx=12, pady=6)
        bar.pack(fill="x", side="bottom")
        tk.Frame(root, bg=T.BORDER, height=1).pack(fill="x", side="bottom")
        self.base_button = button(bar, _t("基本配置", "Base Pose"), lambda: self.seek(None), icon="all", padx=8, pady=3)
        self.base_button.pack(side="left", padx=2)
        self.play_button = button(bar, _t("再生", "Play"), self.play, icon="play", variant="crystal", padx=9, pady=3)
        self.play_button.pack(side="left", padx=3)
        self.seconds = tk.Entry(bar, width=7, justify="center", bg=T.VOID, fg=T.CRYSTAL_BRIGHT,
                                insertbackground=gold, relief="flat", font=T.mono_font(9),
                                highlightthickness=1, highlightbackground=T.BORDER)
        self.seconds.pack(side="left", ipady=3, padx=4)
        self.seconds.bind("<Return>", lambda _: self.seek(self.seconds.get()))
        label(bar, _t("秒", "s")).pack(side="left")
        self.delete_button = button(bar, _t("キー削除", "Del Key"), lambda: self.commit(dict(delete=True)), icon="remove", padx=8, pady=3)
        self.delete_button.pack(side="right", padx=2)
        self.record_button = button(bar, _t("キー登録", "Add Key"), self.apply, icon="key", variant="crystal", padx=9, pady=3)
        self.record_button.pack(side="right", padx=2)
        self.track = tk.Canvas(bar, bg=T.VOID, height=34, width=100,
                               highlightthickness=1, highlightbackground=T.BORDER)
        self.track.pack(side="left", fill="x", expand=True, padx=10)
        self.track.bind("<Configure>", lambda _: self.ticks())
        self.track.bind("<Button-1>", self.scrub)
        self.track.bind("<B1-Motion>", self.scrub)

        side_outer = tk.Frame(root, bg=T.BG, padx=10, pady=8)
        side_outer.pack(side="right", fill="y")
        sec_out = HaloSection(side_outer, _t("配置物", "Objects"), tag="OUTLINER", expand=True, pady=(0, 8), pad=(8, 6))
        self.count = telemetry_pill(sec_out.head_right, text=_t(f"{len(ed.objects)} 個", f"{len(ed.objects)} items"), bg=T.VOID, fg=T.RIM)
        self.count.pack()
        box = tk.Frame(sec_out.body, bg=T.SURFACE)
        box.pack(fill="both", expand=True)
        sb = tk.Scrollbar(box)
        sb.pack(side="right", fill="y")
        self.list = tk.Listbox(box, width=28, height=5, relief="flat", bd=0,
                            highlightthickness=1, highlightbackground=T.BORDER,
                            exportselection=False, bg=T.VOID, fg=fg, selectbackground=T.HALO_TINT,
                            selectforeground=gold, yscrollcommand=sb.set, activestyle="none", font=T.ui_font(9))
        self.list.pack(side="left", fill="both", expand=True)
        sb.configure(command=self.list.yview)
        self.keys = list(ed.objects)
        for k, o in ed.objects.items():
            title = Path(o["file"]).stem if o.get("file") else KIND[o["type"]]
            self.list.insert("end", "  " + title + "    " + k)
        self.list.bind("<<ListboxSelect>>", self.from_list)
        self.list.bind("<Double-1>", lambda _: self.focus())

        sec_tr = HaloSection(side_outer, _t("変換", "Transform"), tag="TRANSFORM", pady=(0, 0), pad=(8, 6))
        self.name = tk.Label(sec_tr.body, bg=T.VOID, fg=T.CRYSTAL_BRIGHT, anchor="w", width=26,
                             font=T.mono_font(9), padx=8, pady=3,
                             highlightthickness=1, highlightbackground=T.BORDER_HI)
        self.name.pack(fill="x", pady=(0, 6))
        self.entries = []
        axis_cols = ("#E06464", "#72C49A", "#8FB8F8", T.HALO, T.CRYSTAL)
        for (title, acol) in zip((
            _t("X   左右  m", "X   Left/Right m"),
            _t("Y   奥行  m", "Y   Depth m"),
            _t("Z   地面  m", "Z   Height m"),
            _t("回転   °", "Rotate  deg"),
            _t("倍率", "Scale"),
        ), axis_cols):
            row = tk.Frame(sec_tr.body, bg=T.SURFACE)
            row.pack(fill="x", pady=2)
            tk.Frame(row, bg=acol, width=3).pack(side="left", fill="y", padx=(0, 6))
            label(row, title, width=14).pack(side="left")
            field = tk.Entry(row, width=11, bg=T.VOID, fg=fg, insertbackground=gold,
                             relief="flat", justify="right", font=T.mono_font(9),
                             highlightthickness=1, highlightbackground=T.BORDER, highlightcolor=T.HALO_DEEP)
            field.pack(side="right", fill="x", expand=True, ipady=3)
            field.bind("<Return>", lambda _: self.apply())
            self.entries.append(field)
        button(sec_tr.body, _t("数値を反映  Enter", "Apply Values  Enter"), self.apply, icon="check", variant="primary", pady=4).pack(fill="x", pady=(7, 4))
        qrow = tk.Frame(sec_tr.body, bg=T.SURFACE)
        qrow.pack(fill="x")
        button(qrow, _t("寄る F", "Focus F"), self.focus, icon="focus", padx=6, pady=3).pack(side="left", expand=True, fill="x", padx=(0, 2))
        button(qrow, _t("全体 A", "All A"), lambda: self.focus(True), icon="all", padx=6, pady=3).pack(side="left", expand=True, fill="x", padx=2)
        button(sec_tr.body, _t("色付き / 無地  C", "Shaded / Clay  C"), self.clay, icon="clay", pady=3).pack(fill="x", pady=(4, 0))
        label(root, mac_tk.words(root, _t(
            "  左クリック 選択・編集   ◆   右ドラッグ 回転   ◆   中ドラッグ 移動   ◆   ホイール ズーム",
            "  Left-click select/edit   ◆   Right-drag orbit   ◆   Middle-drag pan   ◆   Wheel zoom",
        )), fg=T.INK_MUTED).pack(side="bottom", fill="x", pady=3)
        vp = ViewportFrame(root, bg=T.VOID)
        vp.pack(fill="both", expand=True, padx=(10, 0), pady=8)
        c = self.canvas = tk.Canvas(vp.inner, bg=T.VOID, highlightthickness=0)
        c.pack(fill="both", expand=True)
        c.bind("<Configure>", lambda _: self.request())
        c.bind("<Motion>",self.land.hover)
        c.bind("<Button-1>", self.down)
        c.bind("<B1-Motion>", self.motion)
        c.bind("<ButtonRelease-1>", self.up)
        mac_tk.camera(c, self.cam_start, self.cam_move)
        mac_tk.wheel(c, self.zoom)
        root.bind("<KeyPress>", self.key)
        mac_tk.closing(root, self.close)
        self.sync(ed.warning)
        c.focus_set()

    def sync(self, message=""):
        key = self.ed.selected
        if self.keys!=list(self.ed.objects):
            self.keys=list(self.ed.objects)
            self.list.delete(0,"end")
            for k,o in self.ed.objects.items():
                title=Path(o["file"]).stem if o.get("file") else KIND[o["type"]]
                self.list.insert("end","  "+title+"    "+k)
            self.count.configure(text=f"配置物    {len(self.keys)} 個")
        self.list.selection_clear(0, "end")
        if key:
            i = self.keys.index(key)
            self.list.selection_set(i)
            self.list.see(i)
        self.name.configure(text=key or "配置物を選択してください")
        self.ticks()
        self.numbers()
        self.undo_button.configure(state="normal" if self.ed.past else "disabled")
        self.redo_button.configure(state="normal" if self.ed.future else "disabled")
        T = self._t
        unsaved = self.ed.unsaved
        self.save_button.configure(
            bg=T.HALO if unsaved else T.RAISED,
            fg=T.INK_ON_HALO if unsaved else T.INK,
            activebackground=T.HALO_BRIGHT if unsaved else T.HOVER,
            activeforeground=T.INK_ON_HALO if unsaved else T.INK,
        )
        self.status.configure(text=("未保存    " if unsaved else "") +
                              (message or "  ".join(self.ed.world.notes[:1]) or "配置を編集    /    変更は保存時に作品へ反映"))
        self.request()

    def duration(self):
        movie = self.ed.raw.get("movie") or {}
        duration = sum(q["seconds"] for q in movie.get("shots", []))
        return max([duration or 3., self.ed.time or 0.] +
                   [o["keys"][-1]["t"] for o in self.ed.world.tracked])

    def ticks(self):
        c, t = self.track, self.ed.time
        span = max(c.winfo_width()-24, 1)
        end = self.duration()
        c.delete("all")
        T = self._t
        c.create_line(12,18,span+12,18,fill=T.BORDER_HI,width=2)
        for i in range(11):
            x = 12+span*i/10
            c.create_line(x,14,x,22,fill=T.INK_MUTED)
        marks = self.ed.current.get("keys", []) if self.ed.selected else []
        for k in marks:
            x = 12+k["t"]/end*span
            c.create_polygon(x-6,18,x,11,x+6,18,x,25,fill=T.HALO)
        if t is not None:
            x = 12+t/end*span
            c.create_line(x,2,x,34,fill=T.RIM,width=2)
        self.base_button.configure(
            bg=T.HALO if t is None else T.RAISED,
            fg=T.INK_ON_HALO if t is None else T.INK,
            activebackground=T.HALO_BRIGHT if t is None else T.HOVER,
            activeforeground=T.INK_ON_HALO if t is None else T.INK,
        )
        self.seconds.delete(0,"end")
        self.seconds.insert(0, "" if t is None else f"{t:.5f}".rstrip("0").rstrip("."))
        self.record_button.configure(state="normal" if self.ed.selected and t is not None else "disabled")
        self.delete_button.configure(state="normal" if any(k["t"]==t for k in marks) else "disabled")

    def stop(self):
        if self.playing is not None:
            self.root.after_cancel(self.playing)
            self.playing = None
        self.play_button.configure(text="再生")

    def seek(self, t, running=False):
        if self.dragging or self.land.sk.mode:return
        if not running: self.stop()
        try: self.view.seek(None if t is None else float(t))
        except ValueError:
            self.status.configure(text="秒数は0〜86400で指定してください")
            return
        self.sync("時刻指定中    /    数値入力・ドラッグでこの時刻にキーを記録" if t is not None else "")

    def scrub(self, event):
        end = self.duration()
        span = max(self.track.winfo_width()-24, 1)
        t = float(np.clip((event.x-12)/span,0,1))*end
        marks = self.ed.current.get("keys", []) if self.ed.selected else []
        closest = min((k["t"] for k in marks), key=lambda x:abs(t-x), default=None)
        self.seek(closest if closest is not None and abs(t-closest)*span/end < 6 else round(t,3))

    def play(self):
        if self.land.sk.mode:return
        if self.playing is not None: self.stop(); return
        if self.dragging: return
        end = self.duration()
        start = self.ed.time or 0.
        origin = time.monotonic() - (start if start < end else 0.)
        self.play_button.configure(text="停止")
        def tick():
            t = min(round(time.monotonic()-origin, 3), end)
            self.seek(t, running=True)
            if t < end: self.playing = self.root.after(24, tick)
            else: self.stop()
        tick()

    def numbers(self):
        q = pose(self.ed.current) | self.fields if self.ed.selected else None
        self.values = [f"{v:.9g}" for v in (*q["at"], q["lift"], q["turn"], q["scale"])] if q else [""]*5
        for entry, value in zip(self.entries, self.values):
            entry.delete(0, "end")
            entry.insert(0, value)

    def request(self):
        if self.pending is None: self.pending = self.root.after_idle(self.draw)

    def draw(self):
        from PIL import Image, ImageTk
        self.pending = None
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if min(w, h) < 16: return
        points = None
        if self.ed.selected:
            points = self.view.preview(self.fields) if self.dragging else self.view.vertices(self.ed.selected)
        if self.land.sk.strokes:self.land.sk.preview()
        image = self.view.draw((w, h))
        self.photo = ImageTk.PhotoImage(Image.fromarray(image), master=c)
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        self.land.sk.overlay(c)
        if points is None: return
        xy = self.view.project(points)
        x, y = xy.min(0) - 5
        r, b = xy.max(0) + 5
        if max(abs(x), abs(y), abs(r), abs(b)) > 1e6: return
        T = self._t
        c.create_rectangle(x, y, r, b, outline=T.VOID, width=3)
        c.create_rectangle(x, y, r, b, outline=T.HALO, width=1)
        c.create_text(x+3, y-4, anchor="sw", text=self.ed.selected, fill=T.VOID, font=("Segoe UI", 10, "bold"))
        c.create_text(x+2, y-5, anchor="sw", text=self.ed.selected, fill=T.HALO, font=("Segoe UI", 10, "bold"))

    def tool(self, k):
        if self.dragging:return
        if self.land.sk.pending:
            self.land.message("地形の変更を確定するか中止してください")
            return
        if self.land.sk.mode:self.land.cancel()
        self.mode = k
        T = self._t
        for code, b in self.buttons.items():
            on = code == k
            b.configure(
                bg=T.HALO if on else T.RAISED,
                fg=T.INK_ON_HALO if on else T.INK,
                activebackground=T.HALO_BRIGHT if on else T.HOVER,
                activeforeground=T.INK_ON_HALO if on else T.INK,
            )
        self.canvas.focus_set()

    def from_list(self, event):
        selected = self.list.curselection()
        if selected and not self.dragging and not self.land.sk.mode:
            self.ed.select(self.keys[selected[0]])
            self.sync()

    def down(self, event):
        self.stop()
        self.canvas.focus_set()
        if self.land.pointer(event,"down"):return
        xy = (event.x, event.y)
        self.ed.select(self.view.pick(xy))
        self.dragging = xy if self.ed.selected else None
        self.sync()

    def motion(self, event):
        if self.land.pointer(event,"motion"):return
        if not self.dragging: return
        self.fields = self.view.drag(self.mode, self.dragging, (event.x, event.y))
        self.numbers()
        self.request()

    def up(self, event):
        if self.land.pointer(event,"up"):return
        if not self.dragging: return
        start = self.dragging
        self.dragging, self.fields = None, {}
        end = (event.x, event.y)
        if math.dist(start, end) < 3:
            self.view.preview({})
            self.sync()
            return
        self.commit(self.view.drag(self.mode, start, end))

    def commit(self, fields=None, redo=None):
        self.stop()
        message = ""
        try:
            if redo is not None: self.ed.undo(redo)
            else: self.ed.edit(**fields)
        except (ValueError, OSError) as exc: message = str(exc)
        self.view.reset()
        self.sync(message)

    def apply(self):
        if not self.ed.selected: return
        try:
            p = pose(self.ed.current)
            old = [*p["at"], p["lift"], p["turn"], p["scale"]]
            x, y, z, r, s = [float(f.get()) if f.get() != t else v for f, t, v in zip(self.entries, self.values, old)]
            self.commit(dict(at=[x, y], lift=z, turn=angle(r) if self.ed.time is None else r, scale=s))
        except ValueError: self.status.configure(text="数値を確認してください")

    def history(self, redo=False):
        if self.land.sk.pending:
            self.land.message("編集中です。点を削除、またはEscで変更を中止してください")
            return
        self.land.cancel()
        if not self.dragging:
            self.commit(redo=redo)
            self.land.reload()

    def save(self):
        if self.dragging:return False
        if self.land.sk.mode:
            self.land.commit()
            if self.land.sk.mode:return False
        try: self.ed.save()
        except (ValueError, OSError) as exc:
            self.status.configure(text=str(exc))
            return False
        self.sync(self.ed.warning or "保存しました")
        return True

    def close(self):
        from tkinter import messagebox
        self.stop()
        if self.ed.unsaved or self.land.sk.pending:
            question = "配置の変更を保存しますか？" if self.ed.dirty or self.land.sk.pending else "取り消し・やり直しの履歴を保存しますか？"
            yes = messagebox.askyesnocancel("場面編集", question, parent=self.root)
            if yes is None or (yes and not self.save()): return
        self.root.destroy()

    def key(self, event):
        k = event.keysym.upper()
        if self.land.sk.mode:
            if k=="ESCAPE":return self.land.cancel()
            if k in ("RETURN","KP_ENTER"):return self.land.commit()
            if k=="DELETE" and event.widget not in self.land.fields:return self.land.remove()
        if k == "ESCAPE":
            if self.dragging: self.view.preview({})
            self.dragging, self.fields = None, {}
            self.canvas.focus_set()
            self.sync()
        elif mac_tk.held(event):
            if k == "S": self.save()
            if k in ("Z", "Y"): self.history(k == "Y" or bool(event.state & 1))
        elif event.widget not in self.entries+self.land.fields and event.widget != self.seconds and not self.dragging:
            if k in self.buttons: self.tool(k)
            if k == "C": self.clay()
            if k in ("F", "A"): self.focus(k == "A")

    def focus(self, all_objects=False):
        self.view.focus(all_objects)
        self.request()

    def clay(self):
        self.view.clay = not self.view.clay
        self.request()

    def zoom(self, event):
        if self.dragging: return
        self.view.distance = float(np.clip(self.view.distance * .88**(event.delta/120), .15, 1200))
        self.request()

    def cam_start(self, event):
        self.camera = event.x, event.y, event.num

    def cam_move(self, event):
        if self.dragging or not self.camera: return
        x, y, button = self.camera
        dx, dy = event.x-x, event.y-y
        self.camera = event.x, event.y, button
        v = self.view
        if button == 3:
            v.yaw -= dx*.35
            v.pitch = float(np.clip(v.pitch+dy*.3, -85, 85))
        else:
            v.target += v.matrices()[1][:2, :3].T @ [-dx, dy] * v.distance * .728 / v.size[1]
        self.request()


def window(ed):
    import tkinter as tk
    root = tk.Tk()
    Panel(root, ed)
    root.mainloop()
