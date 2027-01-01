"""NS15　CADの直接編集。制御点・断面・寸法を窓で動かし、取り消し・保存・確定まで行う。

窓　　　python -m halo.cad.desk projects/cad_sample/cad.json
AI用　　python -m halo.cad.desk cad.json --list
　　　　python -m halo.cad.desk cad.json --set holeA.radius=7 --set arch.points.2=[0,-20,36] [--save] [--shot 図.png]
　　　　python -m halo.cad.desk 新しい.json --new --make box=lug --make fillet:lug --make difference:body,lug --save

編集の指定は書いた順に行う。--save が無ければ設計ファイルは変えず、変更後の体積・外形だけを返す。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from . import additions
from .live import Live
from .raster import VIEWS, Mesh, View, draw, underlay
from .session import NAMES, POSITION_KEYS, Session, curves, lattice, split
from ..core import mac_tk
from ..core.coords import mm_to_m
from ..core.geom import ROOT, lin
from ..i18n import t as _t

PURPOSES = {"映像 0.05 mm": "film", "ゲーム 0.25 mm": "game", "当たり 0.5 mm": "collision"}
STEPS = {"0.01 mm": .01, "0.1 mm": .1, "0.5 mm": .5, "1 mm": 1., "5 mm": 5., "10 mm": 10.}


def sheets(path):
    """設計の隣の <名前>.view.json。見る向きごとの見本の図。無ければ空。"""
    side = Path(path).with_suffix(".view.json")
    if not side.is_file():
        return {}
    out = {}
    for view, q in json.loads(side.read_text("utf-8-sig")).items():
        if view not in VIEWS or view == "斜め" or set(q) != {"file", "mm_per_px", "origin"} or q["mm_per_px"] <= 0:
            raise ValueError(f"{side.name}: 向きは {'・'.join(list(VIEWS)[:-1])}、値は file・mm_per_px・origin です")
        file = Path(q["file"])
        out[view] = dict(q, file=str(file if file.is_absolute() else side.parent/file))
        if not Path(out[view]["file"]).is_file():
            raise ValueError(f"見本の図がありません {out[view]['file']}")
    return out


def picture(mesh, view, sheet=None, selected=(), clay=False, smooth=2):
    """見本があれば、形を半透明で重ねる。重なり（物の範囲どうしの IoU）も返す。"""
    if sheet is None:
        image, faces = draw(mesh, view, selected, clay, smooth)
        return image, faces, None
    under, body = underlay(sheet, view)
    image, faces = draw(mesh, view, selected, clay, smooth, under)
    on = faces >= 0
    mixed = np.where(on[..., None], image*.55+np.asarray(under)*.45, image).astype(np.uint8)
    either = (on | body).sum()
    return mixed, faces, float((on & body).sum()/either) if either else None


class Desk:
    def __init__(self, root, path, out=None, size=(820, 640), new=False):
        # コマンドだけならTkのない制作環境でも使えるよう、窓を作る時点で読み込む。
        global T, HaloButton, HaloSection, HaloSegment, ViewportFrame, telemetry_pill
        global BG, PANEL, INK, DIM, ACCENT, WARN
        import tkinter as tk
        from tkinter import ttk
        from ..ui import theme as T, HaloButton, HaloSection, HaloSegment, ViewportFrame, telemetry_pill
        BG, PANEL, INK, DIM, ACCENT, WARN = T.BG, T.SURFACE, T.INK, T.INK_DIM, T.HALO, T.WARN
        self.tk, self.ttk, self.root = tk, ttk, root
        self.session = Session(path, new)
        self.young = None               # 足したばかりの操作（ID, 半分にした回数）
        self.sheets = sheets(path)
        self.out = Path(out) if out else ROOT/"work/cad_editor"
        self.live = Live()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.brush = ThreadPoolExecutor(max_workers=1)      # 滑らかな描き直し。操作を止めない
        self.fine = None                # 裏で描いている絵（番号, future）
        self.level = 0                  # いま出ている絵の細かさ
        self.sent = {}                  # 計算へ出した番号 → 設計
        self.good = None                # 形まで確かめた最後の設計
        self.job = self.check = None    # 確定の処理と、そのあとの照合
        self.want_save = None           # 計算待ちの保存は、依頼された設計だけに適用する
        self.trial = None               # 動かしている途中の設計
        self.grab = self.spin = self.lock = None
        self.bounds, self.stats, self.result = {}, {}, None
        self.mesh = Mesh.of({}, lin)
        self.view = View(size)
        self.fitted = False
        self.name = None
        self.loft_index = 0
        self.station_index = 1
        self.section_focus = False
        self.point = None               # 選んだ点の番地
        self.faces = np.full(size[::-1], -1)
        self.stale = True
        self.turn = 0                   # 絵の番号。向き・形・選択が変わるたびに進む
        self.last = 0.
        self.photo = None
        root.title(f"CAD Studio  │  {self.session.path.name}  │  LidaHaloEngine")
        T.apply(root)
        root.configure(bg=BG, padx=0, pady=0)
        self._layout(size)
        self.pick(next(reversed(self.session.outputs)))
        self.submit()
        mac_tk.closing(root, self.close)
        self.alive = True
        self.waits = dict(tick=root.after(15, self.tick), watch=root.after(750, self.watch))

    # ---- 画面の部品 ----
    def button(self, parent, title, run, hot=False, side="left", icon=None, variant=None, padx=9, pady=4):
        v = variant or ("primary" if hot else "normal")
        b = HaloButton(parent, text=title, command=run, variant=v, icon=icon, padx=padx, pady=pady)
        b.pack(side=side, padx=(0, 4))
        return b

    def _layout(self, size):
        tk, ttk = self.tk, self.ttk
        def _top_actions(rbar):
            self.button(rbar, _t("戻す", "Undo"), self.undo, icon="undo", padx=8, pady=3)
            self.button(rbar, _t("やり直す", "Redo"), self.redo, icon="redo", padx=8, pady=3)
            self.button(rbar, _t("再読込", "Reload"), self.reload, icon="refresh", padx=8, pady=3)
            self.button(rbar, _t("確定出力", "Export"), self.confirm, icon="export", variant="crystal", padx=9, pady=3)
            self.button(rbar, _t("保存", "Save"), self.save, hot=True, icon="save", padx=11, pady=3)
        hdr = T.header(self.root, "CAD  STUDIO", subtitle_text=self.session.path.name,
                       right_builder=_top_actions)
        T.license_bar(hdr, pack=True)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")
        left, right = tk.Frame(self.root, bg=BG), tk.Frame(self.root, bg=BG)
        left.grid(row=1, column=0, sticky="n", padx=(14, 0), pady=10)
        right.grid(row=1, column=1, sticky="nsew", padx=14, pady=10)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)
        bar = tk.Frame(left, bg=BG)
        bar.pack(fill="x", pady=(0, 8))
        seg = HaloSegment(bar)
        seg.pack(side="left")
        for name in VIEWS:
            seg.add(_t(name, {"正面": "Front", "背面": "Back", "右": "Right", "左": "Left", "上": "Top", "斜め": "Iso"}.get(name, name)),
                    lambda n=name: self.look(n), padx=8, pady=3)
        seg_extra = HaloSegment(bar)
        seg_extra.pack(side="left", padx=(6, 0))
        seg_extra.add(_t("全体", "Fit"), self.whole, icon="all", padx=8, pady=3)
        seg_extra.add(_t("断面", "Section"), self.section_view, icon="section", padx=8, pady=3)
        self.clay = tk.BooleanVar()
        tk.Checkbutton(bar, text=_t("無地", "Clay"), variable=self.clay, command=self.redraw, bg=BG, fg=INK, selectcolor=T.VOID,
                       activebackground=BG, activeforeground=ACCENT).pack(side="left", padx=8)
        self.step = ttk.Combobox(bar, state="readonly", width=9, values=list(STEPS))
        self.step.set("0.5 mm")
        self.step.pack(side="right")
        tk.Label(bar, text=_t("◆ きざみ", "◆ Step"), bg=BG, fg=T.CRYSTAL, font=T.ui_font(8, "bold")).pack(side="right", padx=5)
        vp = ViewportFrame(left, bg=T.VOID)
        vp.pack()
        c = self.canvas = tk.Canvas(vp.inner, width=size[0], height=size[1], bg=T.VOID, highlightthickness=0)
        c.pack()
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<B1-Motion>", self.drag)
        c.bind("<ButtonRelease-1>", self.release)
        mac_tk.camera(c, lambda e: self.press(e, pan=True), self.drag, self.release)
        mac_tk.wheel(c, lambda e: self.zoom(e, 1.12**(e.delta/120)))
        c.bind("<Double-Button-1>", self.add_corner)
        self.status = tk.StringVar()
        self.note = tk.Label(left, textvariable=self.status, anchor="w", justify="left", bg=BG, fg=T.RIM,
                             wraplength=size[0], height=2)
        self.note.pack(fill="x", pady=(7, 0))
        tk.Label(left, text="点を引く 形を変える　/　空いた所を引く 回す　/　右ドラッグ 平行移動　/　ホイール 拡大　/　"
                            "動かす間に X・Y・Z で軸を固定　/　ダブルクリックで断面の角を追加、Delete で削除",
                 bg=BG, fg=T.INK_MUTED, anchor="w", justify="left", wraplength=size[0]).pack(fill="x")

        # 右ペイン：2つの HaloSection カード
        sec_tree = HaloSection(right, _t("モデル構造", "Model Tree"), tag="MODEL TREE", pady=(0, 8), pad=(10, 8))
        self.purpose = ttk.Combobox(sec_tree.body, state="readonly", values=list(PURPOSES), width=14)
        self.purpose.set("映像 0.05 mm")
        row = tk.Frame(sec_tree.body, bg=T.SURFACE)
        row.pack(fill="x", pady=(0, 6))
        tk.Label(row, text=_t("確定出力の細かさ", "Export Precision"), bg=T.SURFACE, fg=DIM, font=T.ui_font(9)).pack(side="left")
        self.purpose.pack(in_=row, side="right")
        self.purpose.lift()
        tbar = tk.Frame(sec_tree.body, bg=T.SURFACE)
        tbar.pack(fill="x", pady=(0, 6))
        self.plus = tk.Menubutton(tbar, text=_t("◆ ＋ 足す", "◆ + Add"), bg=ACCENT, fg=T.INK_ON_HALO, relief="flat", borderwidth=0,
                                  padx=11, pady=4, font=T.ui_font(9, "bold"),
                                  activebackground=T.HALO_BRIGHT, activeforeground=T.INK_ON_HALO, cursor="hand2")
        self.menu = tk.Menu(self.plus, tearoff=False, bg=PANEL, fg=INK, activebackground=T.HALO_TINT,
                            activeforeground=ACCENT, disabledforeground=T.INK_MUTED, postcommand=self.fill_menu)
        self.plus.config(menu=self.menu)
        self.plus.pack(side="left", padx=(0, 5))
        self.button(tbar, _t("外す", "Remove"), self.take_away, icon="remove", padx=8, pady=3)
        self.button(tbar, _t("出力切替", "Toggle Out"), self.toggle, icon="eye", padx=8, pady=3)
        self.tree = tk.Listbox(sec_tree.body, width=44, height=11, bg=T.VOID, fg=INK, relief="flat",
                               highlightthickness=1, highlightbackground=T.BORDER,
                               selectbackground=T.HALO_TINT, selectforeground=ACCENT,
                               activestyle="none", exportselection=False, font=T.ui_font(9))
        self.tree.pack(fill="x")
        self.tree.bind("<<ListboxSelect>>", lambda _: self.pick(self.ids[self.tree.curselection()[0]])
                       if self.tree.curselection() else None)
        self.tree.bind("<Delete>", lambda _: (self.take_away(), "break")[1])

        sec_param = HaloSection(right, _t("パラメータ", "Parameters"), tag="INSPECTOR", expand=True, pady=(0, 8), pad=(10, 8))
        self.panel = tk.Frame(sec_param.body, bg=T.SURFACE)
        self.panel.pack(fill="both", expand=True)

        self.numbers = tk.StringVar()
        telemetry_pill(right, textvariable=self.numbers, bg=T.VOID, fg=T.RIM,
                       border=T.BORDER).pack(fill="x")
        r = self.root
        for key, run in (("z", self.undo), ("y", self.redo), ("s", self.save)):
            mac_tk.shortcut(r, key, lambda _, f=run: f())
        if mac_tk.aqua(r): r.bind("<Command-Shift-z>", lambda _: self.redo())
        for k in "xyz":
            r.bind(f"<KeyPress-{k}>", lambda _, a=k: self.axis(a))
        r.bind("<Escape>", lambda _: self.cancel())
        r.bind("<Delete>", self.drop_corner)

    def say(self, text, warn=False):
        self.status.set(text)
        self.note.config(fg=WARN if warn else DIM)

    # ---- 選択と数値欄 ----
    def pick(self, name, point=None):
        if self.name != name:
            self.loft_index = 0
            self.station_index = 1
            self.section_focus = False
        self.name, self.point = name, point
        self.ids = list(self.session.rows)
        self.tree.delete(0, "end")
        for k, q in self.session.rows.items():
            mark = "●" if k in self.session.outputs else "　"
            self.tree.insert("end", f" {mark} {k}   {NAMES.get(q['op'], q['op'])}")
        self.tree.selection_set(self.ids.index(name))
        self.tree.see(self.ids.index(name))
        if "stations" not in self.session.row(name):
            self.section_focus = False
        self.show_fields()
        if self.section_focus:
            self.align_section()
        self.redraw()

    def show_fields(self):
        tk = self.tk
        for w in self.panel.winfo_children():
            w.destroy()
        self.entries = {}
        q = self.session.rows[self.name]
        pbg = self.panel.cget("bg")
        tk.Label(self.panel, text=NAMES.get(q["op"], q["op"]), bg=pbg, fg=ACCENT, anchor="w",
                 font=("Yu Gothic UI", 10, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
        title = self.entry(0, 1, "#name", self.name, self.renamed)
        title.config(width=20)
        title.grid(columnspan=3, pady=(0, 6))
        row = 1
        if self.name in self.session.outputs:
            tk.Label(self.panel, text="部品の色", bg=pbg, fg=INK).grid(row=1, column=0, sticky="w")
            color = self.session.outputs[self.name]
            self.entry(1, 1, "#color", color, self.tinted)
            tk.Label(self.panel, bg=color, width=4).grid(row=1, column=2, sticky="w")
            row = 2
        fields = self.session.fields(self.name)
        if q["op"] == "loft" or "stations" in q:
            key = "stations" if "stations" in q else "sections"
            selected = self.section_controls(row, q[key], key)
            row += 2
            fields = [f for f in fields if f".{key}." not in f["address"] or
                      f["address"].startswith(f"{self.name}.{key}.{selected}.")]
        for f in fields[:18]:
            _, keys = split(f["address"])
            station = len(keys)==3 and keys[0]=="stations" and keys[2] in POSITION_KEYS
            label = f"経路断面 {keys[1]}" if station else f["label"][:18]
            if keys[0]=="stations" and keys[-1]=="roll":
                label = "断面の回転"
            tk.Label(self.panel, text=label, bg=pbg, fg=INK, anchor="w").grid(row=row, column=0, sticky="w",
                                                                                  padx=(0, 10), pady=2)
            if f["ref"]:
                for i, ref in enumerate(f["value"] if f["vector"] else [f["value"]]):
                    HaloButton(self.panel, text=ref, variant="crystal", chamfer=3, padx=7, pady=1, font_size=8,
                               parent_bg=pbg, command=lambda n=ref: self.pick(n)).grid(
                        row=row+i//4, column=1+i % 4, sticky="w", padx=(0, 4), pady=1)
                row += (len(f["value"])-1)//4 if f["vector"] else 0
            else:
                items = enumerate(f["value"]) if f["vector"] else [(None, f["value"])]
                for i, value in items:
                    self.entry(row, 1+(i or 0), f["address"]+("" if i is None else f".{i}"), value)
                if station:
                    self.station_mode(row, keys[1], keys[2])
                elif keys == ["stagger"]:
                    for col, (text, value) in enumerate((("左",-.5),("整列",0),("右",.5)), 2):
                        HaloButton(self.panel, text=text, parent_bg=pbg, padx=5, pady=1,
                                   command=lambda x=value: self.edit(self.name+".stagger",x)
                                   ).grid(row=row,column=col,sticky="w")
                else:
                    tk.Label(self.panel, text=f["unit"], bg=pbg, fg=DIM).grid(row=row, column=5, sticky="w")
            row += 1
        if q["op"] in ("hole_pattern", "hole_grid"):
            from .hole_pattern import centers
            from .hole_grid import gap
            holes = centers(q)
            unit = self.session.doc["unit"]
            arc = q["op"]=="hole_pattern"
            if arc or q["rows"] > 1:
                tk.Label(self.panel, text="必要なすき間", bg=pbg, fg=INK).grid(row=row, column=0, sticky="w")
                target = tk.Entry(self.panel, width=9, bg=T.VOID, fg=INK, insertbackground=ACCENT,
                                  relief="flat", highlightthickness=1, highlightbackground=T.BORDER,
                                  highlightcolor=T.HALO_DEEP)
                target.grid(row=row, column=1, sticky="w", ipady=3)
                self.entries["#gap"] = target
                def apply_gap(fill=False):
                    action = "個数を最大に変更" if fill else "配置半径を調整" if arc else "行間隔を調整"
                    self.change(lambda: self.session.fit_gap(self.name, gap_value(target.get()), fill=fill),
                                "すき間に合わせて"+action)
                target.bind("<Return>", lambda _: apply_gap())
                HaloButton(self.panel, text="配置半径" if arc else "行間隔を調整", parent_bg=pbg,
                           padx=5, pady=2, command=apply_gap).grid(row=row, column=2, columnspan=2, sticky="w")
                if arc:
                    HaloButton(self.panel, text="最大個数", parent_bg=pbg, padx=5, pady=2,
                               command=lambda: apply_gap(True)).grid(row=row, column=4, sticky="w")
                tk.Label(self.panel, text=unit, bg=pbg, fg=DIM).grid(row=row, column=5, sticky="w")
                row += 1
            kind = "配列" if arc else "格子"
            hint = f'合計 {len(holes)} 穴。{kind}内の最小すき間 {gap(holes,q["radius"]):.6g} {unit}\n'
            if arc:
                hint += "金色は配置半径と開始角度、水色は終点。\n±360度で全周。最大個数では配置半径を保ちます。"
            else:
                hint += "金色は列間隔、水色は行間隔。千鳥は1行おきに列間隔の最大半分までずらします。"
            tk.Label(self.panel, text=hint,
                     wraplength=315, justify="left", bg=pbg, fg=DIM).grid(
                         row=row, column=0, columnspan=6, sticky="w", pady=(7,0))
            row += 1
        if q["op"] in ("insert", "split"):
            label = "距離で指定" if "t" in q else "位置 t で指定"
            HaloButton(self.panel, text=label, variant="crystal", parent_bg=pbg,
                       command=lambda: self.change(lambda: self.session.switch_position(self.name), label)
                       ).grid(row=row, column=1, columnspan=4, sticky="w", pady=5)
            row += 1
        spots = [h for h in self.handles() if h.kind == "point"]
        if self.point and any(h.address == self.point for h in spots):
            value = self.session.get(self.point)
            tk.Label(self.panel, text="点 "+self.point.split(".", 1)[1], bg=pbg, fg=WARN).grid(row=row, column=0,
                                                                                         sticky="w", pady=(8, 2))
            for i, v in enumerate(value):
                self.entry(row, 1+i, f"{self.point}.{i}", v)
            _, keys = split(self.point)
            if keys[0] == "points":
                spot = ".".join([self.name, "weights", *map(str, keys[1:])])
                try:
                    weight = self.session.get(spot)
                except ValueError:
                    weight = 1
                tk.Label(self.panel, text="重み", bg=pbg, fg=INK).grid(row=row+1, column=0, sticky="w")
                self.entry(row+1, 1, spot, weight)
        elif spots:
            tk.Label(self.panel, text=f"画面の点 {len(spots)} 個。つかんで動かすか、クリックで数値を出す",
                     bg=pbg, fg=DIM, wraplength=330, justify="left").grid(row=row, column=0, columnspan=6, sticky="w",
                                                                         pady=(8, 0))

    def section_controls(self, row, sections, key):
        """ロフトは高さ、スイープは始点からの距離で段を選ぶ。"""
        bg = self.panel.cget("bg")
        unit = self.session.doc["unit"]
        sweep = key == "stations"
        selected = self.station_index if sweep else self.loft_index
        if self.point:
            _, keys = split(self.point)
            if keys[0] == key:
                selected = keys[1]
        i = min(selected, len(sections)-1)
        if sweep:
            self.station_index = i
            positions = self.session.station_distances(self.name)
        else:
            self.loft_index = i
            positions = [s["at"][2] for s in sections]
        axis = "距離" if sweep else "Z"
        box = self.ttk.Combobox(self.panel, name="station" if sweep else "loft", state="readonly", width=22,
                                values=[f"断面 {k}　{axis}={v:.7g} {unit}" for k,v in enumerate(positions)])
        box.current(i)
        box.grid(row=row, column=0, columnspan=3, sticky="w", pady=3)

        def select(event):
            if sweep:
                self.station_index = box.current()
                self.pick(self.name)
            else:
                self.pick(self.name, f"{self.name}.sections.{box.current()}.at")

        box.bind("<<ComboboxSelected>>", select)
        self.tk.Label(self.panel, text=f"追加 {axis} ({unit})", bg=bg, fg=INK).grid(row=row+1, column=0, sticky="w")
        z = self.tk.Entry(self.panel, name="station_distance" if sweep else "loft_z",
                          width=14, bg=T.VOID, fg=INK, insertbackground=ACCENT)
        j = min(i, len(positions)-2)
        middle = positions[j]/2 + positions[j+1]/2
        shown = f"{middle:.10g}"
        z.insert(0, shown)
        z.grid(row=row+1, column=1, columnspan=2, sticky="w", ipady=3)

        def edit(add):
            try:
                value = (middle if z.get()==shown else float(z.get())) if add else i
            except ValueError:
                self.say("追加する位置を数値で指定してください", True)
                return
            try:
                make = self.session.edit_station if sweep else self.session.loft_section
                doc, index = make(self.name, value, add)
                self.session.commit(doc)
            except ValueError as exc:
                self.say(str(exc), True)
                return
            self.grab = self.trial = None
            if sweep:
                self.station_index = index
                self.point = None
            else:
                self.loft_index = min(index, len(self.session.row(self.name)["sections"])-1)
                self.point = f"{self.name}.sections.{self.loft_index}.at"
            self.after_edit(f"断面 {index} を" + ("追加しました" if add else "削除しました"))

        z.bind("<Return>", lambda _: edit(True))
        for offset, label in enumerate(("削除", "追加")):
            HaloButton(self.panel, text=label, command=lambda a=bool(offset): edit(a),
                       parent_bg=bg, padx=8, pady=2).grid(row=row+offset, column=3, columnspan=3, sticky="w")
        return i

    def station_mode(self, row, index, key):
        choices = ("位置 t", "距離 "+self.session.doc["unit"], "全長の割合")
        box = self.ttk.Combobox(self.panel, name=f"position{index}", values=choices, state="readonly", width=11)
        box.current(POSITION_KEYS.index(key))
        box.grid(row=row, column=2, columnspan=4, sticky="w")

        def switch(event):
            target = POSITION_KEYS[box.current()]
            if not self.change(lambda: self.session.switch_station(self.name, index, target),
                               f"経路断面 {index} の位置を保って指定方法を変更しました"):
                box.current(POSITION_KEYS.index(key))

        box.bind("<<ComboboxSelected>>", switch)

    def entry(self, row, column, address, value, run=None):
        text = "true" if value is True else "false" if value is False else str(value)
        e = self.tk.Entry(self.panel, width=9, bg=T.VOID, fg=INK, insertbackground=ACCENT, relief="flat",
                          highlightthickness=1, highlightbackground=T.BORDER, highlightcolor=T.HALO_DEEP)
        e.insert(0, text)
        e.grid(row=row, column=column, sticky="w", padx=(0, 4), ipady=3)
        self.entries[address] = e
        if run:                                     # 名前と色。設計の番地ではない
            def leave(_, before=text):
                if e.winfo_exists() and e.get().strip() != before:
                    run(e.get().strip())
            e.bind("<Return>", leave)
            e.bind("<FocusOut>", leave)
            return e
        e.bind("<Return>", lambda _: self.typed(address))
        e.bind("<FocusOut>", lambda _: self.typed(address, text))
        for key, sign in (("<Up>", 1), ("<Down>", -1)):
            e.bind(key, lambda _, s=sign: self.nudge(address, s))
        return e

    def typed(self, address, before=None):
        e = self.entries.get(address)
        if e is None or not e.winfo_exists() or (before is not None and e.get() == before):
            return
        text = e.get().strip()
        try:
            value = json.loads(text)
        except ValueError:
            value = text                       # 色・側・軸は文字のまま渡し、検査に任せる
        self.edit(address, value)

    def nudge(self, address, sign):
        e = self.entries[address]
        try:
            old = float(e.get())
        except ValueError:
            return "break"
        keys = split(address)[1]
        key = next((k for k in reversed(keys) if isinstance(k, str)), "")
        amount = .05 if key in ("weights", "weight", "t", "fraction", "outer", "holes", "stagger") else 1. if key in (
            "degrees", "angle", "sweep_deg", "count", "rows", "columns", "order", "index") else STEPS[self.step.get()]*(1 if self.session.doc["unit"] == "mm" else .001)
        value = round(old+sign*amount, 9)
        if self.edit(address, int(value) if value == int(value) else value) and address in self.entries:
            self.entries[address].focus_set()
        return "break"

    def edit(self, address, value):
        try:
            changed = self.session.commit(self.session.replaced(address, value))
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            self.say(f"変えられません　{exc}", True)
            return False
        if changed:
            self.after_edit(f"{address} = {value}")
        return True

    # ---- 操作を足す・外す ----
    def fill_menu(self):
        """選んだ操作に合わせて作り直す。足せない物は出さない。"""
        m = self.menu
        m.delete(0, "end")
        for w in m.winfo_children():
            w.destroy()
        m.add_command(label="新しい形", state="disabled")
        for op in additions.NEW:
            m.add_command(label="　"+NAMES[op], command=lambda o=op: self.put(o))
        single, pairs = additions.choices(self.session.doc, self.name)
        if single:
            m.add_separator()
            m.add_command(label=f"{self.name} へ足す", state="disabled")
            for op in single:
                m.add_command(label="　"+NAMES.get(op, op), command=lambda o=op: self.put(o, self.name))
        if pairs:
            m.add_separator()
            m.add_command(label=f"{self.name} と合わせる", state="disabled")
            words = dict(union="和（つなぐ）", difference="差（相手の形で削る）", intersection="積（重なりだけ残す）")
            for op, able in pairs.items():
                sub = self.tk.Menu(m, tearoff=False, bg=PANEL, fg=INK, activebackground=T.HALO_TINT, activeforeground=ACCENT)
                for other in able[:20]:
                    if op == "join_surface":
                        sub.add_command(label=other+"…", command=lambda b=other: self.choose_edges(self.name, b))
                    else:
                        sub.add_command(label=other, command=lambda o=op, b=other: self.put(o, self.name, b))
                m.add_cascade(label="　"+words.get(op, NAMES.get(op, op)), menu=sub)

    def choose_edges(self, left, right):
        """順位は接続前の目安。人が選んだ辺の組を設計に残す。"""
        tk, ttk = self.tk, self.ttk
        original = self.session.doc
        win = tk.Toplevel(self.root, name="edges", bg=BG, padx=16, pady=14)
        win.title("面の接続")
        win.transient(self.root)
        bar = tk.Frame(win, bg=BG)
        bar.pack(fill="x", pady=(0, 10))
        tk.Label(bar, text=f"{left}  →  {right}", font=T.ui_font(11, "bold"),
                 bg=BG, fg=ACCENT).pack(side="left")
        mode = ttk.Combobox(bar, state="readonly", width=15, values=("0　位置", "1　接線まで", "2　曲率まで"))
        mode.current(1)
        mode.pack(side="right")
        style = ttk.Style(win)
        style.configure("Edges.Treeview", background=PANEL, fieldbackground=PANEL, foreground=INK,
                        rowheight=max(24, round(win.winfo_fpixels("17p"))), font=T.mono_font(10))
        style.map("Edges.Treeview", background=[("selected", T.HALO_TINT)], foreground=[("selected", ACCENT)])
        columns = ("左辺", "右辺", "最大隙間 mm", "最大法線角 °", "測定点")
        table = ttk.Treeview(win, name="pairs", columns=columns, show="headings", height=10,
                             style="Edges.Treeview", selectmode="browse")
        for key, width in zip(columns, (65, 65, 128, 128, 72)):
            table.heading(key, text=key)
            table.column(key, width=round(win.winfo_fpixels(f"{width*.75}p")), anchor="center")
        scroll = ttk.Scrollbar(win, command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        foot = tk.Frame(win, bg=BG)
        foot.pack(side="bottom", fill="x", pady=(12, 0))
        scroll.pack(side="right", fill="y")
        table.pack(fill="both", expand=True)
        note = tk.Label(foot, bg=BG, fg=DIM, font=T.ui_font(9))
        note.pack(side="left")

        def current():
            try:
                if self.session.current(original):
                    return True
            except (OSError, ValueError):
                pass
            table.delete(*table.get_children())
            note.config(text="設計を再確認して開き直してください", fg=WARN)
            return False

        def refresh(event=None):
            if not current():
                return
            previous = table.selection()
            table.delete(*table.get_children())
            pairs = self.session.edges(left, right, mode.current())
            for row in pairs:
                a, b = row["left_edge"], row["right_edge"]
                table.insert("", "end", iid=a+","+b, values=(a, b, f'{row["gap_mm"]:.5g}',
                             f'{row["normal_deg"]:.5g}', row["samples"]))
            note.config(text=f"接続前の隙間順　{len(pairs)} 組" if pairs else "測定できる組がありません")
            # 連続性の変更で選択中の辺が外れたら、別の辺を勝手に選ばない。
            chosen = previous if event else table.get_children()[:1]
            if chosen and table.exists(chosen[0]):
                chosen = chosen[0]
                table.selection_set(chosen)
                table.focus(chosen)
                table.see(chosen)

        def apply(event=None):
            if not current():
                return
            if table.selection():
                a, b = table.selection()[0].split(",")
                selected = a, b, mode.current()
                win.destroy()
                self.put("join_surface", left, right, selected)
            elif table.get_children():
                note.config(text="接続する辺を選んでください")

        self.button(foot, "接続する", apply, hot=True, side="right")
        self.button(foot, "取消", win.destroy, side="right")
        mode.bind("<<ComboboxSelected>>", refresh)
        table.bind("<Return>", apply)
        win.bind("<Escape>", lambda _: win.destroy())
        refresh()
        win.grab_set()
        table.focus_set()

    def change(self, make, text, name=None):
        """設計を作り直して確定する。検査で断られたら、何も変えずに理由を出す。"""
        self.grab = self.trial = None
        try:
            doc = make()
            self.session.commit(doc)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            self.say(f"できません　{exc}", True)
            return False
        self.name = name or self.name
        self.point = None
        self.after_edit(text)
        return True

    def put(self, op, source=None, other=None, edges=None):
        made = []
        def make():
            if edges is None:
                doc, name = self.session.added(op, source, other, bounds=self.bounds)
            else:
                doc, name = self.session.joined(source, other, *edges)
            made.append(name)
            return doc
        if self.change(make, "") and made:
            self.young = made[0], 0
            self.pick(made[0])
            self.say(f"{NAMES.get(op, op)} {made[0]} を足しました。右の欄か画面の点で寸法を決めます")
            if op in additions.NEW:
                self.fitted = False                 # 隣に置いた形まで入るように見直す

    def take_away(self):
        name = self.name
        q = self.session.rows[name]
        near = additions.refs(q)
        if self.change(lambda: additions.remove(self.session.doc, name), f"{name} を外しました。「戻す」で戻せます",
                       near[0] if near else None):
            self.young = None

    def toggle(self):
        on = self.name not in self.session.outputs
        self.change(lambda: additions.show(self.session.doc, self.name, on),
                    f"{self.name} を出力に{'入れました' if on else '含めません'}")

    def renamed(self, new):
        self.change(lambda: additions.rename(self.session.doc, self.name, new), f"{self.name} → {new}", new)

    def tinted(self, color):
        self.change(lambda: additions.show(self.session.doc, self.name, True, color), f"{self.name} の色 {color}")

    def after_edit(self, text):
        if self.want_save is not None and self.want_save is not self.session.doc:
            self.want_save = None
            text += "。設計が変わったため、保存待ちを取り消しました"
        self.say(text)
        if self.name not in self.session.rows:
            self.name = next(reversed(self.session.outputs))
        if self.young and self.young[0] not in self.session.rows:
            self.young = None
        self.pick(self.name, self.point if self.exists(self.point) else None)
        self.submit()

    def exists(self, address):
        try:
            self.session.get(address)
            return True
        except (ValueError, AttributeError):
            return False

    # ---- 形の計算 ----
    def submit(self, doc=None, target="game"):
        doc = doc or self.session.doc
        self.sent = {k: v for k, v in self.sent.items() if k > self.live.n-4}
        n = self.live.submit(doc, target)
        self.sent[n] = doc
        return n

    def receive(self, reply):
        doc = self.sent.pop(reply["n"], None)
        if self.check and reply["n"] == self.check.get("n"):
            folder, original = self.check["folder"], self.check["doc"]
            self.check = None
            if reply["ok"]:
                same = self.session.compare_saved(original, folder, reply)
            else:
                same = dict(same=False, reason=reply["error"])
            self.compared = dict(folder=str(folder), **same)
            if same["same"]:
                self.say(f"確定しました。画面の形とコマンドの出力が一致（{same['parts']} 部品・{same['triangles']} 三角）　{folder}")
            else:
                self.say(f"確定出力と画面の形が違います　{same}", True)
            return
        if not reply["ok"]:
            if self.young and doc == self.session.doc and self.young[1] < 4:
                # 足したばかりの寸法が大きすぎただけなら、半分ずつ小さくして試す
                name, count = self.young
                small = additions.softer(doc, name)
                if small is not None:
                    self.session.amend(small)
                    self.young = name, count+1
                    self.pick(name)
                    self.submit()
                    return
            self.young = None
            if doc == self.session.doc or doc == self.trial:
                self.want_save = None
                self.say(f"この値では形を作れません。直前の形を表示中。「戻す」で戻せます　{reply['error']}", True)
            return
        self.result = reply
        self.bounds = reply["bounds"]
        self.mesh = Mesh.of(reply["parts"], lin)
        self.stats = {k: p["stats"] for k, p in reply["parts"].items()}
        self.numbers.set("\n".join(
            f"{k}　体積 {s['volume_mm3']:,.2f} mm³　外形 " + " × ".join(
                f"{b-a:.2f}" for a, b in zip(*s["bounds_mm"])) + " mm" + (
                f"　いちばん薄い所 {s['wall_probe']['minimum_mm']:.3f} mm" if "wall_probe" in s else "")
            + (clearance_text(s["clearance"]) if "clearance" in s else "")
            for k, s in self.stats.items()))
        if doc == self.session.doc:
            self.good = doc
            if self.young and self.young[1]:
                self.say(f"{self.young[0]} は、形を作れる大きさまで {self.young[1]} 回半分にしました")
            self.young = None
            if self.want_save is not None:
                if self.want_save is self.session.doc:
                    self.save()
                else:
                    self.want_save = None
                    self.say("設計が変わったため保存していません。確認してから保存してください", True)
        if not self.fitted:
            self.fitted = True
            self.whole()
        self.redraw()

    # ---- 見る向き ----
    def redraw(self):
        self.stale = True
        self.turn += 1

    def leave_section(self):
        if self.section_focus:
            self.section_focus = False
            self.show_fields()

    def look(self, name):
        self.leave_section()
        self.view.yaw, self.view.pitch = VIEWS[name]
        self.redraw()

    def section_view(self):
        if not self.align_section():
            self.say("任意断面のスイープを選んでください",True)
            return
        self.section_focus = "stations" in self.session.row(self.name)
        self.say("選択した断面を表示中。全体で表示範囲を戻します")
        self.show_fields()
        self.redraw()

    def align_section(self):
        spots = [h for h in self.handles() if h.plane=="section"]
        if not spots:
            return False
        selected = f"{self.name}.stations.{self.station_index}."
        active = next((h for h in spots if h.address.startswith(selected)), spots[0])
        prefix = active.address.split(".section.")[0]+".section."
        spots = [h for h in spots if h.address.startswith(prefix)]
        _,basis = active.frame
        front = -np.cross(*basis)
        self.view.pitch = float(np.degrees(np.arcsin(np.clip(front[2],-1,1))))
        self.view.yaw = float(np.degrees(np.arctan2(front[1],front[0]))) if np.linalg.norm(front[:2])>1e-8 else -90.
        points = np.array([h.position for h in spots])
        self.view.fit(points.min(0),points.max(0))
        return True

    def facing(self):
        return next((k for k, v in VIEWS.items() if v == (self.view.yaw, self.view.pitch)), None)

    def whole(self):
        self.leave_section()
        points = [self.mesh.V, *curves(self.session.values).values()]
        points = np.concatenate([p for p in points if len(p)] or [np.array([[-.05]*3, [.05]*3])])
        self.view.fit(points.min(0), points.max(0))
        self.redraw()

    def zoom(self, e, k):
        before = self.view.move([e.x-(self.view.size[0]-1)/2, e.y-(self.view.size[1]-1)/2])
        self.view.scale = float(np.clip(self.view.scale*k, 1., 1e7))
        after = self.view.move([e.x-(self.view.size[0]-1)/2, e.y-(self.view.size[1]-1)/2])
        self.view.centre = self.view.centre+before-after
        self.redraw()

    # ---- 点をつかむ ----
    def handles(self):
        doc = self.trial or self.session.doc
        return self.visible_handles(self.session.handles(self.name, self.bounds, doc=doc))

    def visible_handles(self, spots):
        """断面の正面表示では、別の段の角が重なってもつかまない。"""
        if not self.section_focus:
            return spots
        prefix = f"{self.name}.stations.{self.station_index}."
        return [h for h in spots if h.address.startswith(prefix)]

    def nearest(self, x, y, reach=11):
        spots = self.handles()
        if not spots:
            return None
        p = self.view.project(np.array([h.position for h in spots]))
        d = np.hypot(p[:, 0]-x, p[:, 1]-y)
        # 重なった点は、原点の印より形の点を、奥より手前を選ぶ。
        order = np.lexsort((-p[:, 2], [h.kind == "origin" for h in spots], np.round(d/3)))
        return spots[order[0]] if d[order[0]] <= reach else None

    def press(self, e, pan=False):
        self.canvas.focus_set()                    # 数値欄の入力を先に確定する
        self.root.update_idletasks()
        self.lock = None
        h = None if pan else self.nearest(e.x, e.y)
        if h:
            self.grab = (h, np.array([e.x, e.y]))
            self.point = h.address if h.kind == "point" or ".sections." in h.address else None
            self.show_fields()
        else:
            self.spin = dict(at=(e.x, e.y), start=(e.x, e.y), pan=pan)
        self.redraw()

    def drag(self, e):
        self.mouse = e
        if self.grab:
            h, start = self.grab
            pixels = np.array([e.x, e.y])-start
            try:
                if h.plane == "uv":
                    doc = self.session.slid(h, self.view.flat, self.view.flat(h.position)+pixels)
                elif h.plane=="section":
                    doc = self.session.slide_section(h,self.view.flat,pixels,STEPS[self.step.get()])
                else:
                    step = STEPS[self.step.get()]
                    doc = self.session.moved(h, self.view.slide(h.position, pixels, h.plane, self.lock), step)
                from .design import parse
                parse(doc)
            except (ValueError, TypeError, ArithmeticError) as exc:
                self.say(f"ここへは動かせません　{exc}", True)
                return
            if doc != (self.trial or self.session.doc):
                self.trial = doc
                self.submit(doc, "collision")       # 動かす間は粗く。放すと通常の細かさで計算し直す
                self.say(f"{h.address} = {self.session.get(h.address, doc)}"+(f"　{self.lock.upper()} 軸" if self.lock else ""))
                self.redraw()
        elif self.spin:
            x, y = self.spin["at"]
            if self.spin["pan"]:
                self.view.centre = self.view.centre-self.view.move([e.x-x, e.y-y])
            else:
                self.view.yaw = (self.view.yaw-(e.x-x)*.4+180) % 360-180
                self.view.pitch = float(np.clip(self.view.pitch+(e.y-y)*.4, -90, 90))
            self.spin["at"] = (e.x, e.y)
            self.redraw()

    def release(self, e):
        if self.grab:
            trial, self.trial, self.grab = self.trial, None, None
            if trial is not None and self.session.commit(trial):
                self.after_edit(self.status.get())
            self.show_fields()
        elif self.spin:
            moved = np.hypot(e.x-self.spin["start"][0], e.y-self.spin["start"][1])
            pan, self.spin = self.spin["pan"], None
            if moved < 3 and not pan:
                self.click(e.x, e.y)
        self.redraw()

    def click(self, x, y):
        """面をクリックすると、その面を作った操作か部品を選ぶ。"""
        h, w = self.faces.shape
        if not (0 <= x < w and 0 <= y < h) or self.faces[y, x] < 0:
            return
        name, label = self.mesh.labels[self.faces[y, x]]
        owner = label.split("/")[0]
        self.pick(owner if owner in self.session.rows else name)
        self.say(f"面 {label}")

    def axis(self, a):
        if self.grab and isinstance(self.root.focus_get(), self.tk.Canvas):
            self.lock = None if self.lock == a else a
            if getattr(self, "mouse", None):
                self.drag(self.mouse)

    def cancel(self):
        """動かしている途中なら、元の位置へ戻す。"""
        if self.grab:
            self.grab = self.trial = None
            self.submit()
            self.say("動かす前に戻しました")
            self.redraw()

    def add_corner(self, e):
        h = self.nearest(e.x, e.y)
        self.corner(h.address if h else self.point, True)

    def drop_corner(self, e):
        if isinstance(e.widget, self.tk.Entry):
            return
        self.corner(self.point, False)

    def corner(self, address, add):
        if not address:
            return
        self.grab = self.trial = None
        try:
            self.session.commit(self.session.corner(address, add))
        except (ValueError, TypeError) as exc:
            self.say(str(exc), True)
            return
        self.point = None
        self.after_edit("角を足しました" if add else "角を外しました")

    # ---- 取り消し・保存・確定 ----
    def undo(self):
        if self.session.undo():
            self.after_edit("1つ戻しました")

    def redo(self):
        if self.session.redo():
            self.after_edit("やり直しました")

    def save(self):
        """形まで作れた設計だけを保存する。計算中なら、終わってから書く。"""
        if self.good != self.session.doc:
            self.want_save = self.session.doc
            self.say("形を確かめてから保存します")
            if self.live.busy is None and self.live.wait is None:
                self.submit()
            return False
        self.want_save = None
        try:
            self.session.save()
        except (OSError, ValueError) as exc:
            self.say(f"保存していません　{exc}", True)
            return False
        self.say(f"保存しました　{self.session.path}")
        return True

    def reload(self):
        self.want_save = None
        try:
            changed = self.session.reload()
        except (OSError, ValueError) as exc:
            self.say(f"再読込できません。今の編集を残しています　{exc}", True)
            return
        self.after_edit("ファイルの内容に合わせました。「戻す」で編集中の案へ戻れます" if changed else "ファイルと一致しています")

    def watch(self):
        if not self.alive:
            return
        try:
            if self.session.changed_outside():
                if self.session.seen is None:
                    self.say("設計ファイルが移動または削除されました。今の編集を残しています", True)
                elif self.session.dirty or self.grab:
                    self.say("外部で更新されました。編集中の案を残しています。「再読込」で外部の版を読みます", True)
                else:
                    self.reload()
        except (OSError, ValueError) as exc:
            self.say(str(exc), True)
        self.waits["watch"] = self.root.after(750, self.watch)

    def confirm(self):
        """保存した設計を制作コマンドと同じ処理で組み立て、画面の形と照合する。"""
        if self.job or self.check:
            return
        if self.session.dirty or self.good != self.session.doc:
            if not self.save():
                if self.want_save is not None:
                    self.say("形を確かめて保存したあとに、もう一度押してください")
                return
        try:
            if not self.session.current(self.session.doc):
                self.say("外部で更新されています。再読込して確かめてから確定してください", True)
                return
        except (OSError, ValueError) as exc:
            self.say(f"確定できません。設計を確認してください　{exc}", True)
            return
        from .__main__ import build
        folder = self.out/f"{self.session.path.stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        target = PURPOSES[self.purpose.get()]
        self.job = (folder, self.session.doc, self.pool.submit(build, self.session.path, folder, target, True), target)
        self.say("組み立てています（STEP・GLB・確認図）")

    # ---- 進行 ----
    def tick(self):
        if not self.alive:
            return
        try:
            reply = self.live.poll()
            if reply:
                self.receive(reply)
            if self.job and self.job[2].done():
                folder, doc, future, target = self.job
                self.job = None
                future.result()
                self.check = dict(folder=folder, doc=doc, target=target)
                self.say("出力と画面の形を照合しています")
            if self.check and self.live.busy is None and self.live.wait is None:
                self.check["n"] = self.submit(self.check["doc"], self.check["target"])
        except Exception as exc:
            self.say(str(exc), True)
        now = time.monotonic()
        if self.stale:
            self.stale = False
            self.last, self.level = now, .5
            self.paint(self.scene(.5)())
        elif self.fine and self.fine[1].done():
            turn, future, level = self.fine
            self.fine = None
            if turn == self.turn:
                self.level = level
                self.paint(future.result())
        elif self.fine is None and self.level < 2 and not self.grab and now-self.last > .12:
            level = 1 if self.level < 1 else 2
            self.fine = self.turn, self.brush.submit(self.scene(level)), level
        self.waits["tick"] = self.root.after(12, self.tick)

    def scene(self, smooth):
        """今の状態の写しを持った描画。裏で走っている間に窓の側が変わってもよい。"""
        selected = [i for i, (name, label) in enumerate(self.mesh.labels) if label.split("/")[0] == self.name
                    and name != self.name]
        args = (self.mesh, replace(self.view), self.sheets.get(self.facing()), selected, self.clay.get(), smooth)
        return lambda: picture(*args)

    def paint(self, result):
        from PIL import ImageTk
        image, self.faces, iou = result
        self.photo = ImageTk.PhotoImage(Image.fromarray(image))
        c = self.canvas
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        doc = self.trial or self.session.doc
        values = self.session.values
        if self.trial:
            from .design import parse
            _, values, _ = parse(self.trial)
        for name, p in curves(values).items():
            chosen = name == self.name
            c.create_line(*self.view.flat(p).ravel(), fill=ACCENT if chosen else T.BORDER_HI, width=2 if chosen else 1)
        q = self.session.row(self.name, doc)
        if q["op"] == "split":
            curve = values[self.name]
            t = curve.knots[-1 if q["side"] == "left" else 0]
            x, y = self.view.flat(curve.evaluate(t)[0])
            c.create_oval(x-5, y-5, x+5, y+5, fill=ACCENT, outline=BG, width=2)
        spots = self.visible_handles(self.session.handles(self.name, self.bounds, values, doc))
        if spots:
            p = self.view.flat(np.array([h.position for h in spots]))
            for i, j in lattice(q, spots):
                c.create_line(*p[i], *p[j], fill=T.RIM, dash=(3, 3))
            if "stations" in q:
                self.station_labels(q["stations"], spots, p)
                prefix = f"{self.name}.stations.{self.station_index}."
                origin, axes = next(h.frame for h in spots if h.address.startswith(prefix))
                self.station_outline(q["stations"][self.station_index]["section"], origin, axes)
                for h, (x,y) in zip(spots,p):
                    if h.address.startswith(prefix):
                        c.create_oval(x-7,y-7,x+7,y+7,outline=WARN,width=2)
            if q["op"] == "loft":
                section = q["sections"][self.loft_index]
                if "radius" in section:
                    angle = np.linspace(0, 2*np.pi, 129)
                    ring = section["radius"] * np.c_[np.cos(angle), np.sin(angle)]
                else:
                    ring = np.asarray(section["profile"])
                line = self.session.metres(np.c_[ring, np.zeros(len(ring))] + section["at"])
                c.create_line(*self.view.flat(line).ravel(), fill=WARN, width=2)
            if q["op"] == "hole_pattern":
                from .hole_pattern import centers
                origin = spots[0].position
                start = q.get("angle",0)%360
                theta = np.deg2rad(np.linspace(start,start+q.get("sweep_deg",360),129))
                circle = origin + float(self.session.metres(q["pitch_radius"]))*np.c_[
                    np.cos(theta),np.sin(theta),np.zeros_like(theta)]
                c.create_line(*self.view.flat(circle).ravel(),fill=T.RIM,dash=(5,4))
                c.create_line(*p[0],*p[1],fill=ACCENT,dash=(4,3))
                if len(spots)==3:
                    c.create_line(*p[0],*p[2],fill="#69dce6",dash=(4,3))
                for xy in centers(q)[1:]:
                    x,y = self.view.flat(np.r_[self.session.metres(xy),origin[2]])
                    c.create_oval(x-2,y-2,x+2,y+2,fill=T.RIM,outline=BG)
            if q["op"] == "hole_grid":
                from .hole_grid import centers
                xy = self.session.metres(centers(q))
                pts = self.view.flat(np.c_[xy,np.full(len(xy),spots[0].position[2])])
                grid = pts.reshape(q["rows"],q["columns"],2)
                for line in (*grid, *grid.transpose(1,0,2)):
                    if len(line)>1:
                        c.create_line(*line[0],*line[-1],fill=T.RIM,dash=(3,5))
                for h, end in zip(spots[1:],p[1:]):
                    tint = ACCENT if h.address.endswith(".pitch_x") else "#69dce6"
                    c.create_line(*p[0],*end,fill=tint,width=2)
            for h, (x, y) in zip(spots, p):
                hot = h.address == self.point or (self.grab and self.grab[0].address == h.address)
                if h.kind in ("grid","arc_end"):
                    tint = ACCENT if h.address.endswith(".pitch_x") else "#69dce6"
                    c.create_oval(x-6,y-6,x+6,y+6,fill=tint,outline=INK if hot else BG,width=2)
                elif h.kind == "pattern":
                    c.create_oval(x-6,y-6,x+6,y+6,fill=ACCENT,outline=BG,width=2)
                elif h.kind == "origin":
                    c.create_line(x-8, y, x+8, y, fill=ACCENT if hot else INK, width=2)
                    c.create_line(x, y-8, x, y+8, fill=ACCENT if hot else INK, width=2)
                else:
                    r = 6 if hot else 4
                    c.create_rectangle(x-r, y-r, x+r, y+r, fill=WARN if hot else BG, outline=INK)
        # 向きの印
        o = np.array([42, self.view.size[1]-42.])
        for k, color in enumerate((T.ERR, T.OK, T.RIM)):
            d = np.array([self.view.basis[k, 0], -self.view.basis[k, 1]])*28
            c.create_line(*o, *(o+d), fill=color, width=2)
            c.create_text(*(o+d*1.35), text="XYZ"[k], fill=color)
        if iou is not None:
            c.create_text(12, 12, anchor="nw", fill="#20303f", text=f"見本との重なり {iou*100:.1f}%",
                          font=("Yu Gothic UI", 12, "bold"))
        if self.good != doc:
            c.create_text(self.view.size[0]-12, 12, anchor="ne", fill=WARN, text="直前の形")

    def station_outline(self, section, origin, axes):
        """制御点を結ぶ破線の上に、選択した外周と穴の実際の輪郭を重ねる。"""
        from .features import loop_points
        def outline(points, color):
            shape = origin + self.session.metres(points) @ axes
            self.canvas.create_line(*self.view.flat(shape).ravel(), fill=color, width=2, tags="station_outline")
        outline(loop_points(section["outer"]), WARN)
        for hole in section.get("holes", []):
            outline(loop_points(hole), "#73ecff")
        if section.get("bores"):
            theta = np.linspace(0,2*np.pi,97)
            circle = np.c_[np.cos(theta),np.sin(theta)]
            for bore in section["bores"]:
                outline(bore["center"] + bore["radius"] * circle, "#73ecff")

    def station_labels(self, rows, spots, points):
        """断面の右端に位置を添える。角の操作点や隣のラベルには重ねない。"""
        c = self.canvas
        groups = {}
        for h, xy in zip(spots, points):
            index = split(h.address)[1][1]
            if index not in groups or xy[0] > groups[index][0]:
                groups[index] = xy
        width, height = self.view.size
        used = []
        for i, (x, y) in groups.items():
            item = rows[i]
            if "distance" in item:
                value = f'{item["distance"]:.5g} {self.session.doc["unit"]}'
            elif "fraction" in item:
                value = f'{item["fraction"]*100:.5g}%'
            else:
                value = f't {item["t"]:.5g}'
            tag = c.create_text(x+28, y, anchor="w", text=f"{i}   {value}", fill=ACCENT, font=T.mono_font(9))
            a,b,d,e = c.bbox(tag)
            a,b,d,e = a-6,b-4,d+6,e+4
            on_point = ((points[:,0]>=a-5)&(points[:,0]<=d+5)&(points[:,1]>=b-5)&(points[:,1]<=e+5))
            if (a<0 or b<0 or d>width or e>height or on_point.any() or
                    any(a<r and d>l and b<bottom and e>top for l,top,r,bottom in used)):
                c.delete(tag)
                continue
            used.append((a,b,d,e))
            c.create_line(x+5,y,a,y,fill=T.HALO_DEEP)
            c.create_rectangle(a,b,d,e,fill=BG,outline=T.HALO_DEEP)
            c.tag_raise(tag)

    def close(self):
        if self.job:
            self.say("組み立て中です。終わってから閉じてください", True)
            return
        self.alive = False
        for k in self.waits.values():
            self.root.after_cancel(k)
        self.live.close()
        self.pool.shutdown(wait=False)
        self.brush.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def clearance_text(info):
    ids = info["indices"]
    other = f"穴{ids[1]}" if info["kind"]=="pair" else "板の側面"
    return f'\n最小余白 {info["minimum_mm"]:.6g} mm（穴{ids[0]}と{other}）'


def summary(reply):
    return {k: dict(volume_mm3=p["stats"]["volume_mm3"], bounds_mm=p["stats"]["bounds_mm"],
                    faces=p["stats"]["faces"], triangles=p["info"]["triangles"],
                    **({"clearance": p["stats"]["clearance"]} if "clearance" in p["stats"] else {}),
                    **({"thinnest_mm": p["stats"]["wall_probe"]["minimum_mm"]} if "wall_probe" in p["stats"] else {}))
            for k, p in reply["parts"].items()}


def step_set(s, text, live):
    address, sep, raw = text.partition("=")
    if not sep:
        raise ValueError(f"番地=値 の形で書いてください {text}")
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    try:
        before = s.get(address)
    except ValueError:
        before = None
    s.commit(s.replaced(address, value))
    return dict(address=address, before=before, after=s.get(address))


def gap_value(raw):
    try:
        return float(raw)
    except ValueError:
        raise ValueError("必要なすき間を正の数で入力してください") from None


def step_gap(s, text, live, *, fill=False):
    from .hole_grid import gap
    from .hole_pattern import centers
    name, sep, raw = text.partition("=")
    if not name or not sep:
        flag = "--fill-arc" if fill else "--fit-gap"
        raise ValueError(f"{flag} 配列ID=必要なすき間 の形で指定してください")
    requested = gap_value(raw)
    doc = s.fit_gap(name, requested, fill=fill)
    row = s.row(name)
    key = "count" if fill else "pitch_radius" if row["op"]=="hole_pattern" else "pitch_y"
    s.commit(doc)
    updated = s.row(name)
    return dict(address=name+"."+key, before=row[key], after=updated[key],
                requested_gap=requested, min_gap=gap(centers(updated),updated["radius"]), unit=s.doc["unit"])


def edge_args(text, count):
    fields = text.split(",")
    if len(fields) == count:
        fields.append("1")
    if len(fields) != count+1 or fields[-1] not in ("0", "1", "2"):
        raise ValueError("左右の面・辺はカンマで区切り、連続性は0・1・2で指定してください")
    return *fields[:-1], int(fields[-1])


def step_join(s, text, live):
    pair, _, name = text.partition("=")
    doc, name = s.joined(*edge_args(pair, 4), name=name or None)
    s.commit(doc)
    return dict(added=name, operation=s.row(name))


def step_make(s, text, live):
    """種類[:元[,相手]][=名前]。寸法は今の形の大きさから決め、作れなければ半分ずつ小さくする。"""
    what, _, name = text.partition("=")
    op, _, near = what.partition(":")
    source, _, other = near.partition(",")
    now = live.solve(s.doc)
    if not now["ok"]:
        raise ValueError(now["error"])
    doc, name = s.added(op, source or None, other or None, name or None, now["bounds"])
    s.commit(doc)
    for _ in range(5):
        reply = live.solve(s.doc)
        small = None if reply["ok"] else additions.softer(s.doc, name)
        if small is None:
            break
        s.amend(small)
    if not reply["ok"]:
        raise ValueError(reply["error"])
    return dict(added=name, operation=s.row(name))


def step_corner(add):
    def run(s, address, live):
        s.commit(s.corner(address, add))
        return dict(address=address, corner="追加" if add else "削除")
    return run


def step_section(add, sweep=False):
    def run(s, text, live):
        name, _, raw = text.partition(",")
        key = "distance"
        if sweep and add and "," in raw:
            key, raw = raw.split(",",1)
        try:
            value = float(raw) if add else int(raw)
        except ValueError:
            raise ValueError("操作のIDと" + ("位置" if add else "断面番号") + "をカンマで区切ってください") from None
        doc, index = s.edit_station(name, value, add, key) if sweep else s.loft_section(name, value, add)
        s.commit(doc)
        return dict(id=name, index=index, section="追加" if add else "削除")
    return run


def step_doc(word, make):
    def run(s, text, live):
        s.commit(make(s.doc, *text.split("=", 1)))
        return {word: text}
    return run


STEPS_OF = dict(set=step_set, make=step_make, join=step_join, add=step_corner(True), drop=step_corner(False),
                **{"fit-gap":step_gap, "fill-arc":lambda s,t,l: step_gap(s,t,l,fill=True),
                   "add-section":step_section(True), "drop-section":step_section(False),
                   "add-station":step_section(True, True), "drop-station":step_section(False, True)},
                remove=step_doc("removed", additions.remove), rename=step_doc("renamed", additions.rename),
                show=step_doc("shown", lambda d, name, color=None: additions.show(d, name, True, color)),
                hide=step_doc("hidden", lambda d, name: additions.show(d, name, False)))


def command(args):
    """窓なし。検査 → 形の計算 → 必要なら保存。どこかで失敗したらファイルは変えない。"""
    s = Session(args.source, args.new)
    if getattr(args, "stations", None) is not None:
        if args.list or args.steps or args.save or args.shot or args.new or args.edges is not None:
            raise ValueError("--stations は設計ファイルだけを指定して単独で実行してください")
        name, _, count = args.stations.partition(",")
        if not count.isdecimal():
            raise ValueError("--stations 曲線ID,分割数 を指定してください")
        return dict(**s.stations(name, int(count)), saved=False)
    if getattr(args, "edges", None) is not None:
        if args.list or args.steps or args.save or args.shot or args.new:
            raise ValueError("--edges は設計ファイルだけを指定して単独で実行してください")
        left, right, order = edge_args(args.edges, 2)
        return dict(left=left, right=right, order=order, candidates=s.edges(left, right, order), saved=False)
    if args.list:
        return s.describe()
    first = s.doc
    changes = []
    with Live() as live:
        for kind, text in args.steps or ():
            changes.append(STEPS_OF[kind](s, text, live))
        old = live.solve(first) if changes and not args.new else None
        new = live.solve(s.doc)
        if not new["ok"]:
            raise ValueError(new["error"])
    result = dict(file=str(s.path), changes=changes, saved=False)
    if old and old["ok"]:
        result["before"] = summary(old)
    result["after"] = summary(new)
    if args.shot:
        mesh = Mesh.of(new["parts"], lin)
        points = np.concatenate([mesh.V, *curves(s.values).values()])
        view = View()
        view.yaw, view.pitch = VIEWS[args.view]
        view.fit(points.min(0), points.max(0))
        image, _, iou = picture(mesh, view, sheets(s.path).get(args.view), clay=args.clay)
        args.shot.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(args.shot)
        result.update(shot=str(args.shot), overlap=iou)
    if args.save and s.dirty:
        s.save()
        result["saved"] = True
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, help="窓の「確定出力」を置く親フォルダ")
    cli.add_argument("--list", action="store_true", help="変えられる番地と今の値")
    cli.add_argument("--edges", metavar="左,右[,連続性]", help="接続前の辺を隙間順に比較する（単独指定）")
    cli.add_argument("--stations", metavar="曲線ID,分割数", help="曲線の全長と等間隔の点をmmで返す（1〜256分割）")
    cli.add_argument("--new", action="store_true", help="無いファイルを、箱1つから始める")

    class Step(argparse.Action):
        """編集は種類をまたいで、書いた順に行う。"""
        def __call__(self, parser, space, value, option=None):
            space.steps = (space.steps or [])+[(option.lstrip("-"), value)]
    for flag, shape, text in (
            ("set", "番地=値", "寸法・点・色などを変える"),
            ("fit-gap", "配列ID=すき間", "必要なすき間から格子の行間隔または円弧・円周の配置半径を決める（設計単位）"),
            ("fill-arc", "配列ID=すき間", "円弧・円周の配置半径を保ち、必要なすき間を満たす最大個数にする"),
            ("make", "種類[:元[,相手]][=名前]", "操作を足す。種類と足せる物は --list に出る"),
            ("join", "左,右,左辺,右辺[,連続性][=名前]", "選んだ辺で曲面を接続する（既定は接線まで）"),
            ("remove", "ID", "操作を外し、元の操作へつなぎ直す"),
            ("rename", "前=後", "IDを変える"),
            ("show", "ID[=色]", "出力に入れる。色も変えられる"),
            ("hide", "ID", "出力から外す"),
            ("add-section", "ID,Z", "ロフトの断面間に指定した高さで断面を追加（設計単位）"),
            ("drop-section", "ID,番号", "ロフトの断面を削除（0始まり、2断面以上を残す）"),
            ("add-station", "ID,[種類,]値", "スイープの経路断面を追加（distance、fraction、t。既定は設計単位の距離）"),
            ("drop-station", "ID,番号", "スイープの中間断面を削除（0始まり）"),
            ("add", "番地", "断面の角を、次の角との間に足す"),
            ("drop", "番地", "断面の角を外す")):
        cli.add_argument("--"+flag, action=Step, dest="steps", metavar=shape, help=text)
    cli.add_argument("--save", action="store_true", help="形まで作れたら設計ファイルへ書く")
    cli.add_argument("--shot", type=Path, help="確認図 PNG")
    cli.add_argument("--view", choices=list(VIEWS), default="斜め")
    cli.add_argument("--clay", action="store_true")
    args = cli.parse_args()
    if args.list or args.edges is not None or args.stations is not None or args.steps or args.shot or args.save:
        try:
            print(json.dumps(dict(ok=True, checked=False, quality="未確認", **command(args)), ensure_ascii=False))
            return 0
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as exc:
            print(json.dumps(dict(ok=False, checked=False, error=str(exc)), ensure_ascii=False))
            return 1
    import tkinter as tk
    try:
        root = tk.Tk()
        Desk(root, args.source, args.out, new=args.new)
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    from halo import license as _license
    _license.notify_startup(sys.argv[1:])
    raise SystemExit(main())
