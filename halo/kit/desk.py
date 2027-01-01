# Copyright (c) 2026 Lida
"""単体版の制作机。変更はメモリ上で再評価し、保存は新しいファイルに限る。"""
from copy import deepcopy
import json
import re
from time import monotonic
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import webbrowser

import numpy as np
from PIL import ImageTk, Image

from ..core.coords import mm_to_m
from ..core.mac_tk import closing, desktop_available, right as right_click, wheel
from ..i18n import t as _t
from ..modelkit import build, produce, open_design, save_design, unique
from .edit import revised
from .preview import Preview
from .playback import Stream, Timer, render

try:
    from ..ui import theme as T
    from ..ui.widgets import HaloButton, HaloSection, HaloSegment, HaloSlider, ViewportFrame
except ImportError:
    T = None
    HaloButton = HaloSection = HaloSegment = HaloSlider = ViewportFrame = None
try:
    from .. import license as _license
except ImportError:
    _license = None

SIZE = 508
VOID = T.VOID if T else "#090A0D"
BG = T.BG if T else "#0F1115"
SURFACE = T.SURFACE if T else "#161920"
RAISED = T.RAISED if T else "#1E222C"
BORDER = T.BORDER if T else "#2A2F3B"
HALO = T.HALO if T else "#E2B86B"
RIM = T.RIM if T else "#B8D0F5"
INK = T.INK if T else "#EDF0F5"
INK_DIM = T.INK_DIM if T else "#969EAD"
INK_ON_HALO = T.INK_ON_HALO if T else "#0D0E12"
NAVY, TEAL = SURFACE, HALO


class Desk:
    def __init__(self, root, path):
        self.root, self.path = root, path or Path.cwd()/"風車.json"
        self.past, self.future = [], []
        notes = []
        if path is None:
            from .sample import example
            self.spec = self.saved = example()
        else:
            self.spec, notes = open_design(path)
            self.saved = self.spec
        self.face = self.pending = self.timer = None
        root.title("Model Kit  │  LidaHaloEngine")
        closing(root, self.close)
        self.status = tk.StringVar()
        self.summary = tk.StringVar()
        self.selection = tk.StringVar()
        self.frames = {}
        self.stream = Stream(SIZE)
        root.bind("<Destroy>", self.destroyed, add="+")
        self.frame_key = self.queued = None
        self.preparing = False
        self.clay = tk.BooleanVar()
        self.quality = tk.BooleanVar()
        if T is not None:
            T.apply(root)
        else:
            root.configure(bg=BG)
            style = ttk.Style(root)
            style.theme_use("clam")
            style.configure(".", font=("Yu Gothic UI", 10), background=BG, foreground=INK)
            style.configure("TButton", padding=(8, 5), background=RAISED, foreground=INK, borderwidth=1)
            style.configure("Go.TButton", background=HALO, foreground=INK_ON_HALO)
            style.configure("Title.TLabel", font=("Yu Gothic UI", 11, "bold"), foreground=INK)

        def button(parent, label, action, primary=False, side="left", icon=None, variant=None):
            if HaloButton is not None:
                v = variant or ("primary" if primary else "normal")
                b = HaloButton(parent, text=label, command=lambda: self.attempt(action),
                               variant=v, icon=icon, padx=9, pady=3)
                b.pack(side=side, padx=2)
                return b
            ttk.Button(parent, text=label, command=lambda: self.attempt(action),
                       style="Go.TButton" if primary else "TButton").pack(side=side, padx=3)

        if T is not None:
            def _header_actions(right_bar):
                button(right_bar, _t("開く", "Open"), self.load, False, "left", icon="open")
                button(right_bar, _t("元に戻す", "Undo"), lambda: self.history(True), False, "left", icon="undo")
                button(right_bar, _t("やり直す", "Redo"), lambda: self.history(False), False, "left", icon="redo")
                button(right_bar, _t("別名保存", "Save As"), self.save, False, "left", icon="save")
                button(right_bar, _t("GLB 出力", "Export GLB"), self.export, True, "left", icon="export")
            T.header(root, "MODEL  KIT", subtitle_var=self.summary, right_builder=_header_actions).pack(fill="x")
        else:
            bar = tk.Frame(root, bg=SURFACE, padx=14, pady=10)
            bar.pack(fill="x")
            tk.Label(bar, text="HALO  ◆  MODEL KIT", bg=SURFACE, fg=HALO,
                     font=("Segoe UI", 12, "bold")).pack(side="left")
            tk.Label(bar, textvariable=self.summary, bg=SURFACE, fg=INK_DIM,
                     font=("Yu Gothic UI", 9)).pack(side="left", padx=14)
            button(bar, _t("GLB 出力", "Export GLB"), self.export, True, "right")
            button(bar, _t("別名保存", "Save As"), self.save, False, "right")
            button(bar, _t("やり直す", "Redo"), lambda: self.history(False), False, "right")
            button(bar, _t("元に戻す", "Undo"), lambda: self.history(True), False, "right")
            button(bar, _t("開く", "Open"), self.load, False, "right")
        self.license_bar = self._build_license_bar(root)
        body = ttk.Frame(root, padding=12)
        body.pack(fill="both", expand=True)
        left, right = ttk.Frame(body), ttk.Frame(body)
        left.pack(side="left", anchor="n")
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        def row(parent, bg=None):
            group = tk.Frame(parent, bg=bg) if bg else ttk.Frame(parent)
            group.pack(fill="x", pady=3)
            return group

        def combo(group, title, width, callback, values=(), bg=None):
            lbl = tk.Label(group, text=title, bg=bg, fg=INK_DIM, font=("Yu Gothic UI", 9, "bold")) if bg else ttk.Label(group, text=title, style="Title.TLabel")
            lbl.pack(side="left", padx=(0, 6))
            ctrl = ttk.Combobox(group, state="readonly", values=values, width=width)
            ctrl.pack(side="left", padx=(0, 8))
            if values:
                ctrl.current(0)
            ctrl.bind("<<ComboboxSelected>>", lambda e: self.attempt(callback))
            return ctrl

        controls = row(left)
        self.target = combo(controls, _t("用途", "Target"), 8, self.change_target, ("film", "game", "physics"))
        self.clip = combo(controls, _t("動作", "Clip"), 12, self.change_clip)
        if HaloButton is not None:
            self.play = HaloButton(controls, text=_t("再生", "Play"), icon="play", variant="crystal",
                                   command=self.toggle, padx=10, pady=3)
            self.play.pack(side="left")
        else:
            self.play = ttk.Button(controls, text=_t("再生", "Play"), command=self.toggle)
            self.play.pack(side="left")
        ttk.Checkbutton(controls, text=_t("無地", "Clay"), variable=self.clay, command=self.draw).pack(side="right")
        ttk.Checkbutton(controls, text=_t("精密", "HQ"), variable=self.quality,
                        command=lambda:self.attempt(self.draw)).pack(side="right",padx=5)
        if ViewportFrame is not None:
            vp = ViewportFrame(left, bg=VOID)
            vp.pack(pady=(4, 2))
            self.canvas = tk.Canvas(vp.inner, width=SIZE, height=SIZE, bg=VOID, highlightthickness=0)
        else:
            self.canvas = tk.Canvas(left, width=SIZE, height=SIZE, bg=VOID,
                                    highlightthickness=1, highlightbackground=BORDER)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.pick)
        right_click(self.canvas, lambda e: setattr(self, "origin", (e.x, e.y, self.yaw, self.pitch)), self.orbit)
        wheel(self.canvas, lambda e: self.magnify(1.15**(e.delta/120)))
        self.yaw, self.pitch, self.zoom = 0, 12, 1
        if HaloSlider is not None:
            self.time = HaloSlider(left, resolution=.01, from_=0, to=1, height=30,
                                   bg=BG, command=self.schedule)
        else:
            self.time = tk.Scale(left, orient="horizontal", resolution=.01, from_=0, to=1,
                                 bg=BG, fg=INK_DIM, troughcolor=SURFACE, activebackground=HALO,
                                 highlightthickness=0, bd=0, command=self.schedule)
        self.time.pack(fill="x", pady=(4, 2))
        self.time.bind("<ButtonPress-1>", lambda event: self.stop())
        loop = row(left)
        self.range_text = tk.StringVar()
        ttk.Label(loop, textvariable=self.range_text, foreground=RIM).pack(side="left")
        if HaloSegment is not None:
            seg_play = HaloSegment(loop)
            seg_play.pack(side="right")
            seg_play.add("前", lambda: self.attempt(lambda: self.step(-1)), icon="prev", padx=6, pady=2)
            seg_play.add("次", lambda: self.attempt(lambda: self.step(1)), icon="next", padx=6, pady=2)
            seg_play.add("ここから", lambda: self.attempt(lambda: self.mark("start")), padx=7, pady=2)
            seg_play.add("ここまで", lambda: self.attempt(lambda: self.mark("end")), padx=7, pady=2)
            seg_play.add("全区間", lambda: self.attempt(lambda: self.mark("all")), padx=7, pady=2)
        else:
            for delta, label in ((-1,"前コマ"),(1,"次コマ")):
                ttk.Button(loop, text=label, width=6,
                           command=lambda d=delta: self.attempt(lambda: self.step(d))).pack(side="left", padx=3)
            button(loop, "全区間", lambda: self.mark("all"), side="right")
            button(loop, "ここまで", lambda: self.mark("end"), side="right")
            button(loop, "ここから", lambda: self.mark("start"), side="right")
        nav = row(left)
        if HaloSegment is not None:
            seg_cam = HaloSegment(nav)
            seg_cam.pack(side="left")
            for deg, label in [(0, "正面"), (45, "斜め"), (90, "横"), (180, "後ろ")]:
                seg_cam.add(label, lambda deg=deg: self.attempt(lambda: self.front(deg)), padx=9, pady=3)
            button(nav, "先読み", self.prepare, icon="spark", variant="crystal", side="left")
        else:
            for deg, label in [(0, "正面"), (45, "斜め"), (90, "横"), (180, "後ろ")]:
                button(nav, label, lambda deg=deg: self.front(deg))
            button(nav,"先読み",self.prepare)
        ttk.Label(nav,text="右ドラッグ回転  ホイール拡大", style="Dim.TLabel").pack(side="right")

        rbg = SURFACE if HaloSection is not None else None
        if HaloSection is not None:
            sec1 = HaloSection(right, _t("シーン・部品", "Scene & Parts"), tag="ASSET", pady=(0, 8), pad=(10, 7))
            sec2 = HaloSection(right, _t("変形・材質", "Transform & Material"), tag="TRANSFORM", pady=(0, 8), pad=(10, 7))
            sec3 = HaloSection(right, _t("設計 JSON", "Design JSON"), tag="INSPECTOR", expand=True, pady=(0, 0), pad=(10, 7))
            p1, p2, p3 = sec1.body, sec2.body, sec3.body
        else:
            p1 = p2 = p3 = right

        self.scene_line = row(p1, bg=rbg)
        self.scene = combo(self.scene_line,_t("シーン","Scene"),24,self.change_scene, bg=rbg)
        self.part = combo(row(p1, bg=rbg), _t("部品","Part"), 24, self.change_part, bg=rbg)
        self.compression = combo(row(p1, bg=rbg), _t("GLB圧縮","GLB Comp."), 15, lambda:None, ("なし","meshopt","khr","draco"), bg=rbg)
        lbl_sel = tk.Label(p1, textvariable=self.selection, wraplength=380, bg=rbg, fg=RIM, anchor="w", justify="left") if rbg else ttk.Label(p1, textvariable=self.selection, wraplength=380, foreground=TEAL)
        lbl_sel.pack(anchor="w", pady=(4, 0))

        moves = row(p2, bg=rbg)
        self.delta = []
        for axis, acol in (("X", "#E06464"), ("Y", "#72C49A"), ("Z", "#8FB8F8")):
            if rbg:
                tk.Label(moves, text=axis, bg=rbg, fg=acol, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(6, 2))
            else:
                ttk.Label(moves, text=axis).pack(side="left", padx=4)
            entry = ttk.Entry(moves, width=7)
            entry.insert(0, "0")
            entry.pack(side="left")
            self.delta.append(entry)
        (tk.Label(moves, text="mm", bg=rbg, fg=INK_DIM) if rbg else ttk.Label(moves, text="mm")).pack(side="left", padx=5)
        actions = row(p2, bg=rbg)
        button(actions, _t("移動", "Move"), lambda: self.append("move"), True, icon="move")
        button(actions, _t("線形細分", "Subdivide"), lambda: self.append("subdiv"), icon="layers")
        button(actions, _t("全体選択", "Select All"), self.change_part, icon="cube")
        button(actions, _t("UV・骨", "UV / Rig"), self.inspect, False, icon="bone", variant="crystal")
        paint = row(p2, bg=rbg)
        self.material = combo(paint, _t("材質", "Material"), 15, lambda: None, bg=rbg)
        button(paint, _t("元の面に割当", "Assign Face"), self.assign, icon="check")

        self.section = combo(row(p3, bg=rbg), _t("編集項目", "Field"), 25, self.load_field, bg=rbg)
        editor = row(p3, bg=rbg)
        scroll = ttk.Scrollbar(editor)
        scroll.pack(side="right", fill="y")
        self.text = tk.Text(editor, width=41, height=13, font=("Consolas", 10), wrap="none",
                            bg=VOID, fg=INK, insertbackground=HALO,
                            selectbackground=T.HALO_TINT if T else "#252016",
                            selectforeground=HALO, highlightthickness=1, highlightbackground=BORDER,
                            undo=True, relief="flat", padx=8, pady=8, yscrollcommand=scroll.set)
        self.text.pack(fill="both", expand=True)
        scroll.config(command=self.text.yview)
        horizontal = ttk.Scrollbar(p3, orient="horizontal", command=self.text.xview)
        horizontal.pack(fill="x")
        self.text.config(xscrollcommand=horizontal.set)
        changes = row(p3, bg=rbg)
        button(changes, _t("変更を適用", "Apply"), self.apply_field, True, icon="check")
        button(changes, _t("入力を破棄", "Revert"), lambda: self.load_field(force=True), icon="undo")
        hint_text = _t("値は JSON 形式。座標は m、動作は秒。", "JSON format. Coordinates in m, clips in s.")
        hint_lbl = tk.Label(p3, text=hint_text, bg=rbg, fg=INK_DIM, justify="left") if rbg else ttk.Label(p3, text=hint_text, justify="left")
        hint_lbl.pack(anchor="w", pady=(3, 0))
        if T is not None:
            T.status_bar(root, textvariable=self.status, padx=14, pady=6)[0].pack(fill="x", side="bottom")
        else:
            tk.Label(root, textvariable=self.status, bg=SURFACE, fg=RIM, anchor="w",
                     padx=14, pady=7, font=("Yu Gothic UI", 9), wraplength=870).pack(fill="x")
        self.refresh(self.spec)
        self.status.set(" / ".join(notes) or _t(
            "左クリックで面を選択。時間を動かすと書き出し後の姿勢を確認できます。",
            "Left-click a face to select. Scrub timeline to inspect exported pose.",
        ))

    def inspect(self):
        from .inspector import Inspector
        self.clean()
        self.stop()
        if "parts" not in self.spec:
            raise ValueError("MC35の単一網目はGLBに出力して開き直すと、UV・骨を編集できます")
        return Inspector(self)

    def attempt(self, action):
        try:
            action()
        except (ValueError, TypeError, OSError, ArithmeticError, RuntimeError, ImportError) as e:
            self.status.set(str(e)[:230])

    def clean(self):
        if self.text.edit_modified():
            raise ValueError("編集中の値を「変更を適用」または「入力を破棄」で確定してください")

    def change_target(self):
        try:
            self.clean()
            self.refresh(self.spec)
        except Exception:
            self.target.set(self.report["target"])
            raise

    def refresh(self, spec):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"preview.glb"
            report = produce(spec, self.path.parent, path, self.target.get())
            preview = Preview(path)
        self.spec, self.preview, self.report = spec, preview, report
        self.face = self.highlight_key = None
        self.parts = spec.get("parts", {"灯台": spec})
        self.summary.set(f'{len(self.parts)} 部品    {report["vertices"]:,} 頂点    {report["triangles"]:,} 三角形')
        scenes = spec.get("scenes",[])
        self.scene["values"] = [f"{i+1}  {s.get('name','')}" for i,s in enumerate(scenes)]
        if scenes:
            self.scene.current(preview.scene)
            self.scene.configure(state="readonly")
        else:
            self.scene.set("すべての部品")
            self.scene.configure(state="disabled")
        self.part["values"] = list(self.parts)
        active = scenes[preview.scene]["parts"] if scenes and "parts" in scenes[preview.scene] else []
        if active and self.part.get() not in active:
            self.part.set(active[0])
        elif self.part.get() not in self.parts:
            self.part.current(0)
        self.clip["values"] = ["休止", *preview.clips]
        if self.clip.current() < 0:
            self.clip.current(int(bool(preview.clips)))
        self.change_clip()
        self.change_part()

    def change_scene(self):
        try:
            self.clean()
            self.commit(dict(self.spec,scene=self.scene.current()))
        except Exception:
            self.scene.current(self.preview.scene)
            raise

    def change_clip(self):
        self.stop()
        self.motion = None if self.clip.current() == 0 else self.clip.get()
        times = self.preview.times.get(self.motion, [0])
        self.time.config(to=float(times[-1]))
        self.set_range(0, round(100*self.time.cget("to")))
        self.play.config(state="normal" if self.steps else "disabled")
        self.draw()

    def view_key(self):
        return (self.preview,self.motion,self.yaw,self.pitch,self.zoom,self.clay.get(),self.quality.get())

    def set_range(self, start, end):
        self.start, self.end = start, end
        self.steps = (end-start+3)//4
        self.range_text.set(f"{start/100:.2f} ～ {end/100:.2f} 秒   /   {self.steps} コマ")
        self.frames.clear()
        self.frame_key = None

    def mark(self, edge):
        if not self.motion or not self.steps:
            raise ValueError("区間を指定する動作を選んでください")
        self.stop()
        pos = round(100*self.time.get())
        start, end = 0, round(100*self.time.cget("to"))
        if edge == "start":
            start, end = pos, self.end
        elif edge == "end":
            start, end = self.start, pos
        if start >= end:
            raise ValueError("終了は開始より後の時刻を指定してください")
        self.set_range(start, end)
        self.status.set("終了時刻の直前までを繰り返します。「先読み」は区間の先頭からです。")

    def step(self, delta):
        if not self.steps:
            raise ValueError("コマを送る動作を選んでください")
        self.stop()
        pos = round(100*self.time.get())
        if self.start <= pos < self.end:
            # コマの間から戻るときは、直前のコマに合わせる。
            offset = pos-self.start
            i = offset//4+1 if delta>0 else (offset-1)//4
        else:
            i = 0 if delta>0 else -1
        self.time.set((self.start+4*(i % self.steps))/100)
        self.draw()

    def prepare(self):
        self.stop()
        self.clean()
        if not self.motion or not self.steps:
            raise ValueError("先読みする動作を選択してください")
        self.frames.clear()
        self.frame_key = self.view_key()
        self.preparing = True
        self.play.config(text="中止")
        self.timer = Timer(self.root,self.fill_frame)
        self.fill_frame()

    def fill_frame(self):
        if self.frame_key != self.view_key():
            self.stop()
            return
        limit = min(120, self.steps)
        index = len(self.frames)
        try:
            self.stream.stage(self.frame_key, ((i, self.start+4*i) for i in
                              range(index, min(limit,index+Stream.depth))), self.frames)
            while index < limit:
                item = self.stream.take(index)
                if item is None:
                    break
                _, pos, pair = item
                self.frames[pos] = pair
                index += 1
        except Exception as error:
            self.stop()
            self.status.set(str(error))
            return
        if index == limit:
            self.stop()
            self.time.set(self.start/100)
            self.draw()
            self.status.set(f"{limit} コマを先読みしました。再生で確認できます。")
            return
        self.status.set(f"先読み中   {index} / {limit}")
        self.timer.schedule(3)

    def destroyed(self, event):
        if event.widget is self.root:
            if self.timer is not None:
                self.timer.close()
                self.timer = None
            self.stream.close()

    def stop(self):
        self.stream.clear()
        self.queued = None
        if self.preparing:
            self.preparing = False
            self.status.set("先読みを停止しました")
        if self.timer is not None:
            self.timer.close()
            self.timer = None
        self.play.config(text="再生")

    def toggle(self):
        if self.timer is not None:
            self.stop()
        elif self.motion and self.steps:
            if self.pending is not None:
                self.root.after_cancel(self.pending)
                self.pending = None
            pos = round(100*self.time.get())
            self.first = (pos-self.start)//4 if self.start<=pos<self.end else 0
            self.index = 0
            self.started = None
            self.play.config(text="停止")
            self.timer = Timer(self.root,self.tick)
            self.tick()

    def play_time(self, index):
        return self.start + 4*((self.first+index) % self.steps)

    def stage_frame(self):
        key = self.view_key()
        if key != self.frame_key:
            self.frames.clear()
            self.frame_key = None
        times = ((i, self.play_time(i)) for i in range(self.index, self.index+Stream.depth))
        self.stream.stage(key, times, self.frames)

    def tick(self):
        try:
            self.stage_frame()
            now = monotonic()
            due = 0 if self.started is None else int((now-self.started)*25)
            # 短い動作が遅れた場合に限り、この視点で描いた組を次の周に使う。
            # 再利用中は全時刻を順に埋める。長い動作は経過時間に追従する。
            short = not self.frames and self.steps <= self.stream.loop_limit
            if due>self.index and (short or len(self.frames)==self.steps):
                if short and self.stream.loop is None:
                    self.stream.loop = {}
                self.started = now-self.index/25
                due = self.index
            item = self.stream.take(due)
            if item is None and short and self.started is not None and due>=self.index:
                if self.stream.loop is None:
                    self.stream.loop = {}
            if item is not None:
                _, pos, pair = item
                if self.stream.loop is not None:
                    self.stream.loop[pos] = pair
                self.queued = self.stream.key, pos, pair
                self.time.set(pos/100)
                self.draw()
                if self.started is None:
                    self.started = monotonic()
                self.index = due+1
                self.stage_frame()
        except Exception as error:
            self.stop()
            self.status.set(str(error))
            return
        # Tkのアイドル通知は連続入力中に遅れる。時刻が来ても描画中なら
        # 再描画や待機をせず、停止・面選択などを処理してから取りに戻る。
        delay = 2 if self.started is None or due>=self.index else max(
            1,round(1000*(self.started+self.index/25-monotonic())))
        self.timer.schedule(delay)

    def change_part(self):
        try:
            self.clean()
        except ValueError:
            self.part.set(self.current)
            raise
        self.current = self.part.get()
        self.face = None
        self.selection.set("選択中   /   部品全体")
        self.material["values"] = list(self.spec["palette"]) if "parts" in self.spec else []
        self.material.set("")
        self.update_image(self.paint)
        self.fields = {"操作履歴": ("steps",)}
        if "parts" in self.spec:
            self.fields = {"操作履歴": ("parts", self.current, "steps")}
            for k, title in [("weights", "骨の重み"), ("bone", "固定する骨"), ("inverse_binds", "逆バインド行列"),
                             ("morphs", "変形キー"), ("normals","法線"), ("tangents","接線"),
                             ("morph_normals","法線の変形"), ("morph_tangents","接線の変形"),
                             ("uv", "UV"), ("materials", "面の材質"), ("vertices", "頂点"), ("faces", "面")]:
                if k in self.parts[self.current]:
                    self.fields[title] = ("parts", self.current, k)
            for i in range(1,8):
                if f"uv{i}" in self.parts[self.current]:
                    self.fields[f"UV{i}"] = ("parts", self.current, f"uv{i}")
            if "scenes" in self.spec:
                self.fields["シーンの構成"] = ("scenes",)
            for k, title in [("cameras","カメラ"),("palette", "材質"), ("bones", "骨"), ("clips", "動作")]:
                for name in self.spec.get(k, {}):
                    self.fields[f"{title} / {name}"] = (k, name)
            labels = {"translation":"移動", "rotation":"回転", "scale":"拡縮", "weights":"変形"}
            for name, clip in self.spec.get("clips", {}).items():
                for i, track in enumerate(clip.get("tracks", [])):
                    target = track.get("bone", track.get("part"))
                    key = f"{labels[track['path']]} / {target} / {name} #{i+1}"
                    self.fields[key] = ("clips", name, "tracks", i)
        self.fields["設計全体"] = ()
        self.section["values"] = list(self.fields)
        if self.section.get() not in self.fields:
            self.section.current(0)
        self.load_field()

    def load_field(self, force=False):
        if not force and self.text.edit_modified():
            self.section.set(self.last_section)
            self.clean()
        self.last_section = self.section.get()
        value = self.spec
        for k in self.fields[self.last_section]:
            value = value[k] if isinstance(k, int) else value.get(k, [])
        self.text.delete("1.0", "end")
        self.text.insert("1.0", json.dumps(value, indent=2, ensure_ascii=False))
        self.text.edit_reset()
        self.text.edit_modified(False)

    def apply_field(self):
        path = self.fields[self.last_section]
        value = json.loads(self.text.get("1.0", "end"), object_pairs_hook=unique)
        new = deepcopy(self.spec)
        obj = new
        for k in path[:-1]:
            obj = obj[k]
        if path:
            obj[path[-1]] = value
        else:
            new = value
        self.commit(new)

    def commit(self, new):
        old = self.spec
        new = revised(new, [], self.path.parent, self.path.parent)
        self.text.edit_modified(False)
        self.refresh(new)
        self.past.append(old)
        self.future.clear()
        self.status.set("変更を適用しました。別名保存で設計を残せます。")

    def history(self, undo):
        self.clean()
        src, dest = (self.past, self.future) if undo else (self.future, self.past)
        if src:
            old = self.spec
            self.refresh(src[-1])
            src.pop()
            dest.append(old)
            self.status.set("元に戻しました" if undo else "やり直しました")

    def append(self, op):
        self.clean()
        new = deepcopy(self.spec)
        p = new["parts"][self.current] if "parts" in new else new
        steps = p.setdefault("steps", [])
        if p.get("cursor", len(steps)) != len(steps):
            raise ValueError("操作履歴の末尾にcursorを戻してから追加してください")
        i = len(steps)+1
        while any(s["id"] == f"desk{i}" for s in steps):
            i += 1
        step = dict(id=f"desk{i}", op=op, targets=[self.target.get()])
        if op == "move":
            step["delta"] = mm_to_m([float(e.get()) for e in self.delta]).tolist()
            if self.face is not None:
                step["ids"] = [self.face]
        else:
            step["scheme"] = "linear"
        steps.append(step)
        self.commit(new)

    def source_face(self):
        if self.face and "parts" in self.spec:
            match = re.match(r"^f([0-9]+)(?:/|$)", self.face)
            if match:
                return int(match[1])
        return None

    def assign(self):
        self.clean()
        i = self.source_face()
        if i is None or self.material.current() < 0:
            raise ValueError("部品設計の元の面に対応する面と材質を選んでください")
        new = deepcopy(self.spec)
        new["parts"][self.current]["materials"][i] = self.material.get()
        self.commit(new)
        self.status.set(f"元の面 f{i} に材質を割り当てました。全用途と細分後の子面に反映されます。")

    def calculate(self,time):
        return render(self.view_key(),time,SIZE)

    def draw(self):
        if self.frame_key!=self.view_key():
            self.frames.clear()
            self.frame_key = None
        at = self.time.get()
        queued,self.queued = self.queued,None
        pos = round(at*100)
        if queued and queued[:2]==(self.view_key(),pos):
            self.paint,self.pixels = queued[2]
        else:
            self.paint,self.pixels = self.frames.get(pos) or self.calculate(at)
        self.highlight()

    def highlight(self):
        if self.face is None:
            self.update_image(self.paint)
            return
        key = self.current,self.face
        if self.highlight_key != key:
            reports = self.report.get("parts")
            report = reports[self.current] if reports else self.report
            self.selected = [k for k,(n,b,t) in enumerate(self.preview.pick)
                             if n in (None,self.current) and report["primitives"][b]["face_ids"][t]==self.face]
            self.highlight_key = key
        rgb = np.array(self.paint)
        rgb[np.isin(self.pixels, self.selected)] = [10, 180, 171]
        self.update_image(Image.fromarray(rgb))

    def update_image(self, image):
        if hasattr(self,"photo"):
            self.photo.paste(image)
        else:
            self.photo = ImageTk.PhotoImage(image,master=self.root)
            self.canvas.create_image(0,0,anchor="nw",image=self.photo)

    def schedule(self, *_):
        if self.pending is None and self.timer is None:
            self.pending = self.root.after(24, self.redraw)

    def redraw(self):
        self.pending = None
        self.attempt(self.draw)

    def front(self, yaw):
        self.yaw, self.pitch, self.zoom = yaw, 12., 1.
        self.draw()

    def magnify(self, factor):
        self.zoom = min(6., max(.3, self.zoom*factor))
        self.schedule()

    def orbit(self, event):
        x, y, yaw, pitch = self.origin
        self.yaw = yaw+(event.x-x)*.65
        self.pitch = max(-90., min(90., pitch+(event.y-y)*.5))
        self.schedule()

    def pick(self, event):
        self.stop()
        i = self.pixels[event.y, event.x]
        if i < 0 or self.text.edit_modified():
            return
        name, batch, j = self.preview.pick[i]
        if name is not None:
            self.part.set(name)
        self.change_part()
        report = self.report["parts"][name] if name is not None else self.report
        faces = report["primitives"][batch]["face_ids"]
        self.face = faces[j]
        source = self.source_face()
        if source is not None:
            self.material.set(self.parts[self.current]["materials"][source])
        self.selection.set(f"選択中   /   {self.face}")
        self.highlight()

    def load(self):
        self.clean()
        if self.spec != self.saved and not messagebox.askyesno(
                "制作机", "保存していない変更を破棄して開きますか？", parent=self.root):
            return
        name = filedialog.askopenfilename(parent=self.root, initialdir=self.path.parent,
                                          filetypes=[("JSON / GLB / glTF", ("*.json", "*.glb", "*.gltf")), ("GLB", "*.glb")])
        if not name:
            return
        previous, self.path = self.path, Path(name)
        try:
            spec, notes = open_design(self.path)
            self.refresh(spec)
        except Exception:
            self.path = previous
            raise
        self.saved = self.spec
        self.past.clear()
        self.future.clear()
        self.status.set(" / ".join([f"開きました   /   {self.path.name}", *notes]))

    def save(self):
        self.clean()
        name = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            initialdir=self.path.parent, title="新しい名前で保存")
        if name:
            path = Path(name)
            save_design(revised(self.spec, [], self.path.parent, path.parent), path)
            self.saved = self.spec
            self.status.set(f"設計を保存しました   /   {path.name}")

    def export(self):
        self.clean()
        name = filedialog.askdirectory(parent=self.root, initialdir=self.path.parent,
                                       title="出力先の親フォルダを選択")
        if name:
            out = Path(name)/(self.path.stem+"_"+self.target.get())
            k = 2
            while out.exists():
                out = out.with_name(f"{self.path.stem}_{self.target.get()}_{k}")
                k += 1
            build(self.spec, self.path.parent, out, self.target.get(), views=True,
                  clip=self.motion or "", time=self.time.get(), quality=self.quality.get(),
                  compression=self.compression.get() if self.compression.current()>0 else None)
            self.status.set(f"出力しました   /   {out}")

    def _build_license_bar(self, parent):
        if T is not None:
            return T.license_bar(parent, pack=True)
        if _license is None:
            return None
        st = _license.status()
        if st.get("commercial"):
            return None
        fanbox_url = st.get("fanbox_url") or st.get("booth_url") or "https://lida-vt.fanbox.cc/plans"
        bar = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        bar.pack(fill="x")
        inner = tk.Frame(bar, bg=SURFACE, padx=12, pady=4)
        inner.pack(fill="x")
        if st.get("state") == "upgrade_required":
            msg = _t(
                f"◆ {st['badge']}  │  公式 FANBOX で v{st['engine_major']} 更新ライセンスをご確認ください",
                f"◆ {st['badge']}  │  Renew your v{st['engine_major']} license on official FANBOX",
            )
        else:
            msg = _t(
                f"◆ {st['badge']}  │  商用利用には公式 FANBOX（個人/法人・v{st['engine_major']}.x込み）をご利用ください",
                f"◆ {st['badge']}  │  Commercial use requires a Personal/Corporate plan on FANBOX (incl. v{st['engine_major']}.x)",
            )
        label_font = ("Yu Gothic UI", 9)
        tk.Label(inner, text=msg, bg=SURFACE, fg=HALO, font=label_font, anchor="w").pack(side="left", fill="x", expand=True)
        tk.Button(
            inner, text="×", command=bar.pack_forget,
            bg=SURFACE, fg=INK_DIM, relief="flat", bd=0, padx=6, pady=2,
            cursor="hand2", font=label_font,
        ).pack(side="right", padx=(6, 0))
        open_url = lambda url=st["fanbox_url"]: webbrowser.open(url)
        if HaloButton is not None:
            HaloButton(
                inner, text="FANBOX で支援", variant="primary",
                command=open_url, parent_bg=SURFACE, padx=10, pady=2,
            ).pack(side="right")
        else:
            ttk.Button(
                inner, text="FANBOX で支援", command=open_url, style="Go.TButton",
            ).pack(side="right")
        return bar

    def close(self):
        if self.text.edit_modified() or self.spec != self.saved:
            if not messagebox.askyesno("制作机", "保存していない変更を破棄して閉じますか？", parent=self.root):
                return
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.stop()
        self.root.destroy()


def open_desk(path):
    if not desktop_available():
        raise RuntimeError("macOSの画面に接続できません。Macのデスクトップから制作机を開いてください。"
                           "画面なしでもCLIのbuildとeditは使えます。")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"制作机にはデスクトップ環境が必要です。CLIのbuildとeditも使えます。{exc}") from exc
    Desk(root, path)
    root.mainloop()
