# Copyright (c) 2026 Lida
"""ローカル編集机。設計値の編集・再描画・シート出力を同じ処理に通す。"""
import json
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageTk
from . import validate, PRESETS, read
from .catalog import catalog, describe, adjust, lock_particles
from .sim import Simulation
from .draw import render, over
from .lit import Lit
from .setting import wanted
from .bake import bake
from .inspector import Inspector
from ..core import mac_tk
from ..core.geom import ROOT
from ..i18n import t as _t
from ..ui import theme as T
from ..ui.widgets import (
    HaloButton,
    HaloSection,
    HaloSlider,
    ViewportFrame,
    telemetry_pill,
)

# 互換定数（外部参照用）— HALO CELESTIAL OBSIDIAN
BG, PANEL, INK, DIM, ACCENT = T.BG, T.SURFACE, T.INK, T.INK_DIM, T.HALO


class Desk:
    def __init__(self, root, d, out, original=None):
        self.root, self.out = root, out
        self.path = out/"effect.json"
        self.saved = None
        self.snapshot = None
        self.seen = None
        root.title("Lida Halo   /   VFX Studio")
        T.apply(root)
        root.configure(bg=BG)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job, self.playing, self.dirty = None, False, False
        self.white, self.clay = tk.BooleanVar(), tk.BooleanVar()
        self.lit, self.painter = tk.BooleanVar(), Lit()
        self.info = tk.StringVar()
        self.frame = tk.IntVar()
        self.status = tk.StringVar(value=_t("左で確認、右で編集。Ctrl + Enter で反映", "Preview left, edit right. Ctrl + Enter to apply"))
        self.next_time = 0
        self.cache = {}
        self.history = []
        self.merge, self.merge_at, self.grab = None, 0, None
        self.hidden = {}
        self.ready = False

        # 上部ブランドヘッダー（光学テクスチャ付き）
        hdr = T.header(root, "VFX STUDIO", subtitle_text=_t("設計値の編集・実測・シート出力", "Edit design, preview & export sprite sheets"))
        T.license_bar(hdr, pack=True)
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew")

        main = tk.Frame(root, bg=BG, padx=14, pady=10)
        main.grid(row=1, column=0, columnspan=2, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        left = tk.Frame(main, bg=BG)
        left.grid(row=0, column=0, sticky="n")
        right = tk.Frame(main, bg=BG)
        right.grid(row=0, column=1, padx=(16, 0), sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        top = tk.Frame(left, bg=BG)
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text="◆", fg=T.CRYSTAL, bg=BG, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 5))
        tk.Label(top, text="PREVIEW", fg=T.HALO, bg=BG, font=T.brand_font(9, "bold")).pack(side="left")
        for title, var in [(_t("白背景", "White BG"), self.white), (_t("無地", "Clay"), self.clay), (_t("光と歪み", "Lit & Warp"), self.lit)]:
            ttk.Checkbutton(top, text=title, variable=var, command=self.refresh).pack(side="right", padx=(8, 0))

        # 四隅光学レティクルで額装したプレビュー
        vp = ViewportFrame(left, bg=T.VOID)
        vp.pack()
        self.image = tk.Label(vp.inner, bg=T.VOID, borderwidth=0)
        self.image.pack()
        self.show(np.zeros((440, 440, 4), np.uint8))

        bar = tk.Frame(left, bg=BG)
        bar.pack(fill="x", pady=(8, 4))
        self.play = self.button(bar, _t("再生", "Play"), self.toggle, True, icon="play")
        self.button(bar, _t("前", "Prev"), lambda: self.skip(-1), icon="prev")
        self.button(bar, _t("次", "Next"), lambda: self.skip(1), icon="next")
        telemetry_pill(bar, textvariable=self.info).pack(side="right")

        self.scale = HaloSlider(
            left, from_=0, to=1, resolution=1, variable=self.frame,
            command=lambda _: self.refresh(), height=32, bg=BG,
        )
        self.scale.pack(fill="x", pady=(0, 6))

        # 左下部コントロールをセクションカードで整理
        ctrl_sec = HaloSection(left, _t("プリセット・調整", "Presets & Tuning"), tag="CTRL", pady=(0, 0), pad=(8, 6))
        tools = tk.Frame(ctrl_sec.body, bg=T.SURFACE)
        tools.pack(fill="x")
        self.button(tools, "−45°", lambda: self.change("yaw", -45))
        self.button(tools, "+45°", lambda: self.change("yaw", 45))
        self.preset = ttk.Combobox(tools, state="readonly", width=22, values=[
            f'{r["title"]}  /  {name}' for name, r in catalog().items()])
        self.preset.pack(side="right")
        self.preset.bind("<<ComboboxSelected>>", lambda _: self.change("preset", PRESETS[self.preset.current()]))

        quick = tk.Frame(ctrl_sec.body, bg=T.SURFACE)
        quick.pack(fill="x", pady=(6, 0))
        self.control = ttk.Combobox(quick, width=18)
        self.control.pack(side="left")
        self.control.bind("<<ComboboxSelected>>", lambda _: self.suggest())
        self.amount = ttk.Entry(quick, width=11)
        self.amount.pack(side="left", padx=6)
        self.amount.bind("<Return>", lambda _: self.tune())
        self.button(quick, _t("調整", "Tune"), self.tune, True)

        compose = tk.Frame(ctrl_sec.body, bg=T.SURFACE)
        compose.pack(fill="x", pady=(6, 0))
        self.prompt = ttk.Entry(compose, width=33)
        self.prompt.insert(0, _t("緑の毒の霧と泡", "green poison mist and bubbles"))
        self.prompt.pack(side="left", padx=(0, 6), fill="x", expand=True)
        self.button(compose, _t("組み立て", "Build"), self.build, icon="spark")

        # 右ペイン：操作バー・層バー・タイムライン・インスペクタ/JSONタブ
        tx = tk.Frame(right, bg=BG)
        tx.pack(fill="x", pady=(0, 6))
        self.button(tx, _t("反映", "Apply"), self.apply, True, padx=9)
        self.button(tx, _t("戻す", "Undo"), self.undo, icon="undo", padx=8)
        self.button(tx, _t("JSON保存", "Save JSON"), self.store, icon="save", padx=8)
        self.button(tx, _t("再読込", "Reload"), lambda: self.reload(manual=True), padx=8)
        self.button(tx, _t("粒子固定", "Lock Seeds"), lambda: self.change("lock"), padx=8)
        self.button(tx, _t("検査", "Inspect"), self.inspect, padx=8)
        self.button(tx, _t("シート出力", "Export Sheet"), self.export, icon="export", padx=8)

        layers = tk.Frame(right, bg=BG)
        layers.pack(fill="x", pady=(0, 6))
        self.layer = ttk.Combobox(layers, state="readonly", width=18)
        self.layer.pack(side="left", padx=(0, 6))
        self.layer.bind("<<ComboboxSelected>>", lambda _: (self.locate(), self.refresh()))
        self.button(layers, _t("表示切替", "Toggle"), lambda: self.change("hide"), padx=9)
        self.button(layers, _t("複製", "Dup"), lambda: self.change("copy"), padx=9)
        self.button(layers, _t("3D再生", "3D Live"), self.live, True, icon="cube", padx=10)

        options = tk.Frame(right, bg=BG)
        options.pack(fill="x", pady=(0, 6))
        self.crater = tk.BooleanVar(value=False)
        self.cuda = tk.BooleanVar()
        self.sort = tk.BooleanVar()
        for label, var, action in ((_t("地形破壊を試す", "Test Crater"), self.crater, None),
                                   (_t("CUDA流体", "CUDA Fluid"), self.cuda, "fluid_backend"),
                                   (_t("層の奥行き順", "Depth Sort"), self.sort, "depth_sort")):
            ttk.Checkbutton(
                options, text=label, variable=var,
                command=(lambda k=action, v=var: self.change(k, v.get())) if action else None,
            ).pack(side="left", padx=(0, 12))

        track_frame = tk.Frame(right, bg=T.BORDER, padx=1, pady=1)
        track_frame.pack(fill="x", pady=(0, 7))
        self.track = tk.Canvas(track_frame, width=412, height=92, bg=T.VOID, highlightthickness=0)
        self.track.pack(fill="x")
        self.track.bind("<Button-1>", self.seek_track)
        self.track.bind("<B1-Motion>", self.drag_track)
        self.track.bind("<ButtonRelease-1>", lambda _: setattr(self, "grab", None))
        self.track.bind("<Configure>", lambda _: self.draw_track())

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)
        self.panel = Inspector(self.tabs, self)
        text = tk.Frame(self.tabs, bg=BG)
        self.tabs.add(self.panel, text=_t("  部品  ", "  Layers  "))
        self.tabs.add(text, text="  JSON  ")
        self.editor = tk.Text(
            text, width=48, height=20, bg=T.VOID, fg=INK, insertbackground=T.HALO,
            selectbackground=T.CRYSTAL_TINT, selectforeground=T.INK,
            relief="flat", undo=True, padx=12, pady=10,
            font=T.mono_font(10), wrap="none",
        )
        scroll = ttk.Scrollbar(text, command=self.editor.yview)
        scroll.pack(side="right", fill="y")
        self.editor.config(yscrollcommand=scroll.set)
        self.editor.pack(fill="both", expand=True)
        mac_tk.shortcut(self.editor, "Return", lambda _: (self.apply(), "break")[1])

        sb, _ = T.status_bar(root, self.status)
        sb.grid(row=2, column=0, columnspan=2, sticky="ew")

        self.load(d)
        self.highlight(d)
        self.refresh()
        # 読み込みと起動の間に別の版になった場合も上書きしない。
        try:
            data = self.file_bytes()
            if data is not None and validate(json.loads(data.decode("utf-8-sig"))) == (original or d):
                self.snapshot = self.seen = data
                self.saved = original or d
        except (OSError, ValueError, RecursionError):
            pass
        self.watch()
        mac_tk.closing(root, self.close)
        root.after(20, self.poll)

    def button(self, parent, title, fn, hot=False, icon=None, padx=10, pady=4):
        b = HaloButton(
            parent, text=title, command=fn,
            variant="primary" if hot else "normal",
            icon=icon, padx=padx, pady=pady,
        )
        b.pack(side="left", padx=(0, 5))
        return b

    def load(self, d, replace=True):
        sim = Simulation(d)
        self.design = d
        self.cuda.set(d.get("fluid_backend")=="cuda")
        self.sort.set(d.get("depth_sort",False))
        info = describe(d)
        if "file" in info:
            self.preset.current(PRESETS.index(info["file"][:-5]))
        else:
            self.preset.set("カスタム")
        choices = list(info["controls"])
        self.control["values"] = choices
        if self.control.get() not in choices:
            self.control.set(choices[0] if choices else "")
            self.suggest()
        self.sim = sim
        self.cache.clear()
        if replace:
            self.lit.set(wanted(d))
            self.editor.delete("1.0", "end")
            self.editor.insert("1.0", json.dumps(d, indent=2, ensure_ascii=False))
        self.applied_text = self.editor.get("1.0", "end-1c")
        selected = self.layer.get()
        names = [q["name"] for q in d["layers"]]
        self.layer["values"] = names
        self.layer.current(names.index(selected) if selected in names else 0)
        self.scale.config(to=d["frames"]-1)
        self.frame.set(min(d["frames"]-1, self.frame.get()))
        self.refresh()

    def commit(self, d, layer=None, note="", merge=None):
        """画面からの変更を1つ入れる。同じつまみを続けて動かした分は、取り消し1回にまとめる"""
        now = time.monotonic()
        if d == self.design:
            return
        if not (merge and merge==self.merge and now-self.merge_at<1.2):
            self.history.append(self.design)
        self.merge, self.merge_at = merge, now
        self.load(d)
        if layer and layer in self.layer["values"]:
            self.layer.set(layer)
        self.refresh()
        if note:
            self.status.set(note)

    def highlight(self, d):
        peak = describe(d).get("peak", d["frames"]/d["fps"]/3)
        if d.get("clock"):
            x,y = zip(*d["clock"])
            peak = np.interp(peak,y,x)
        self.frame.set(min(d["frames"]-1, round(peak*d["fps"])))
        self.refresh()

    def build(self):
        from .compose import assemble,prompt
        if not self.apply():
            return
        try:
            d = assemble(prompt(self.prompt.get()))
        except ValueError as e:
            self.status.set(str(e))
            return
        self.history.append(self.design)
        self.load(d)
        self.layer.current(0)
        self.crater.set(any(q["name"]=="plume" for q in d["layers"]))
        self.highlight(d)
        self.status.set(f'{len(d["layers"])}層を組み立てました。帯をクリックすると層と時刻を選べます')

    def draw_track(self):
        if not hasattr(self,"design"):
            return
        from .sim import play_time
        c,d = self.track,self.design
        c.delete("all")
        count,fps=d["frames"],d["fps"]
        cw = max(412,c.winfo_width())
        w=cw-135
        # 微細な時間グリッド線
        for i in range(0, 5):
            gx = 128 + w * i / 4.0
            c.create_line(gx, 0, gx, 92, fill=T.BORDER, dash=(2, 3))
        c.create_line(124, 0, 124, 92, fill=T.BORDER_HI)
        self.first = min(max(self.layer.current()-2,0),max(0,len(d["layers"])-5))
        times = np.array([play_time(d,i/fps) for i in range(count)])
        for i,q in enumerate(d["layers"][self.first:self.first+5]):
            y=10+i*18
            selected = self.first+i==self.layer.current()
            if selected:
                c.create_rectangle(0, y-8, cw, y+8, fill=T.RAISED, outline="")
                c.create_rectangle(0, y-8, 3, y+8, fill=T.CRYSTAL, outline="")
            c.create_text(8,y,text=q["name"][:16],anchor="w",fill=T.HALO if selected else DIM,
                          font=T.mono_font(9))
            start=q.get("start",0)
            end=start+q.get("life",1)+(q.get("emit",0) if q["type"]=="particles" else 0)
            a,b = np.searchsorted(times,[start,end])
            if a<b:
                show = q.get("enabled",True) and not q.get("muted") and (q.get("opacity",1) or "opacity" in q.get("curves",{}))
                color = q["colors"][len(q["colors"])//2] if show else "#3B4252"
                c.create_rectangle(128+w*a/count,y-4,128+w*b/count,y+4,fill=color,outline=T.CRYSTAL if selected else "")
            for t,_ in q.get("curves",{}).get("opacity",[]):
                x=128+w*np.searchsorted(times,t+start)/count
                c.create_line(x,y-6,x,y+6,fill=INK)
        x=128+w*(self.frame.get()+.5)/count
        c.create_line(x,0,x,92,fill=T.HALO,width=2)
        c.create_polygon(x,0,x+5,5,x,10,x-5,5,fill=T.HALO,outline=T.CRYSTAL_BRIGHT)

    def seek_track(self,event):
        d = self.design
        if self.playing:
            self.toggle()
        self.layer.current(min(len(d["layers"])-1,self.first+max(0,event.y//18)))
        q = d["layers"][self.layer.current()]
        a,b = self.bar(q)
        # 帯の右端は長さ、帯の中は始まりの時刻を動かす。帯の外は時刻の移動だけ
        self.grab = dict(x=event.x,name=q["name"],mode="life" if abs(event.x-b)<=6 else "start" if a<event.x<b else "seek",
                         start=q.get("start",0),life=q.get("life",1),on=False)
        if event.x>=128:
            ratio=(event.x-128)/(max(412,self.track.winfo_width())-135)
            self.frame.set(min(d["frames"]-1,int(ratio*d["frames"])))
        self.locate()
        self.refresh()

    def bar(self, q):
        """帯の左右の位置。draw_track と同じ式"""
        from .sim import play_time
        d = self.design
        w = max(412,self.track.winfo_width())-135
        times = np.array([play_time(d,i/d["fps"]) for i in range(d["frames"])])
        end = q.get("start",0)+q.get("life",1)+(q.get("emit",0) if q["type"]=="particles" else 0)
        return [128+w*k/d["frames"] for k in np.searchsorted(times,[q.get("start",0),end])]

    def drag_track(self,event):
        g,d = self.grab,self.design
        if not g:
            return
        w = max(412,self.track.winfo_width())-135
        if g["mode"]=="seek":
            self.frame.set(min(d["frames"]-1,max(0,int((event.x-128)/w*d["frames"]))))
            self.refresh()
            return
        if not g["on"] and abs(event.x-g["x"])<4:
            return
        g["on"] = True
        move = (event.x-g["x"])/w*d["frames"]/d["fps"]
        key = g["mode"]
        value = round(max(.02 if key=="life" else 0,g[key]+move),3)
        from .stack import put
        self.panel.edit(lambda d: put(d,g["name"],key,value),g["name"],
                        f'{g["name"]}  {"長さ" if key=="life" else "始まり"} {value} 秒',(g["name"],key))

    def inspect(self):
        """不具合を探し、直し方つきで一覧にする"""
        if self.job and self.job[0] in ("check","export") or not self.apply():
            return
        if self.playing:
            self.toggle()
        from .review import check
        self.status.set("検査中…")
        self.job = ("check", self.pool.submit(check, self.design), self.design)
        self.dirty = True

    def found(self, r, d):
        from .review import fix
        rows = r["issues"]
        self.status.set("検査しました。見つかった不具合はありません" if not rows else f"検査で {len(rows)} 件見つかりました")
        if getattr(self,"report",None) and self.report.winfo_exists():
            self.report.destroy()
        self.report = box = tk.Toplevel(self.root,bg=BG,padx=16,pady=14)
        T.apply(box)
        box.title("検査の結果 ｜ Lida Halo")
        if not rows:
            tk.Label(box,text="枠の切れ・消え残り・白飛びなど9種を調べ、見つかりませんでした。",bg=BG,fg=INK).pack()
        for x in rows:
            wrap = tk.Frame(box, bg=T.ERR if x["must"] else T.WARN, padx=0, pady=0)
            wrap.pack(fill="x", pady=4)
            row = tk.Frame(wrap, bg=PANEL, padx=12, pady=8, highlightbackground=T.BORDER, highlightthickness=1)
            row.pack(fill="x", padx=(3, 0))
            top = tk.Frame(row, bg=PANEL)
            top.pack(fill="x")
            tk.Label(top,text=("直す  " if x["must"] else "注意  ")+x["title"]+(f'　{x["layer"]}' if x["layer"] else "　全体")+f'　{x["at"]:.2f}秒',
                     bg=PANEL,fg="#F29B8E" if x["must"] else "#F5C591",font=T.ui_font(10,"bold")).pack(side="left")
            def go(x=x):
                if x["layer"] in self.layer["values"]:
                    self.layer.set(x["layer"])
                self.frame.set(min(self.design["frames"]-1,max(0,round(x["at"]*self.design["fps"]))))
                self.locate()
                self.refresh()
            def mend(x=x,wrap=wrap):
                if self.panel.edit(lambda d: fix(d,x),x["layer"],f'直しました。{x["how"]}'):
                    wrap.destroy()
            if x["fix"]:
                self.button(top,"直す",mend,True).pack(side="right",padx=(6,0))
            self.button(top,"場所を見る",go).pack(side="right",padx=(6,0))
            tk.Label(row,text=x["text"]+"\n直し方　"+x["how"],bg=PANEL,fg=INK,justify="left",anchor="w",wraplength=620).pack(fill="x")

    def suggest(self):
        targets = describe(self.design)["controls"].get(self.control.get(), [])
        self.amount.delete(0, "end")
        if targets:
            first = targets[0]
            value = first["value"]
            if isinstance(value, list):
                self.amount.insert(0, json.dumps(value, separators=(",",":")))
            else:
                self.amount.insert(0, "2倍" if first["field"]=="count" else "1.3倍")

    def tune(self):
        request = self.control.get()+"="+self.amount.get()
        if not self.apply():
            return
        try:
            d, changes = adjust(self.design, [request])
        except ValueError as e:
            self.status.set(str(e))
            return
        self.history.append(self.design)
        self.load(d)
        self.layer.set(changes[0]["layer"])
        self.locate()
        self.status.set("  /  ".join(
            f'{c["layer"]}.{c["field"]}  {c["before"]} → {c["after"]}' for c in changes)[:180])

    def locate(self):
        name = json.dumps(self.layer.get(), ensure_ascii=False)
        pos = self.editor.search(name, "1.0", stopindex="end")
        if pos:
            self.editor.yview(pos)
            self.editor.mark_set("insert", pos)

    def change(self, action, value=None):
        if not self.apply():
            return
        index = self.layer.current()
        d = json.loads(self.editor.get("1.0", "end"))
        layer = d["layers"][index]
        if action == "preset":
            d = read(value)
            index = 0
        elif action=="fluid_backend":
            if value and sys.platform=="darwin":
                self.cuda.set(False)
                self.status.set("CUDA流体は、Macでは使えません（NVIDIAのGPUが要ります）。流体はCPUで計算します")
                return
            d[action] = "cuda" if value else "cpu"
        elif action=="depth_sort":
            d[action] = value
        elif action == "yaw":
            d["yaw"] = (d["yaw"]+value+180)%360-180
        elif action == "hide":
            # 透明にした気体の流れには粒子が引き続き乗る
            if layer.get("muted") or "opacity" in layer.get("curves",{}):
                layer["muted"] = not layer.get("muted",False)
            elif layer.get("opacity", 1) == 0:
                layer["opacity"] = self.hidden.pop(layer["name"], 1)
            else:
                self.hidden[layer["name"]] = layer.get("opacity", 1)
                layer["opacity"] = 0
        elif action == "lock":
            d, changes = lock_particles(d)
            if not changes:
                self.status.set("未固定の粒子層はありません")
                return
        elif action == "copy":
            # 挿入で後続の粒子が変わらないようにし、複製だけに別の乱数を割り当てる。
            d, _ = lock_particles(d)
            layer = d["layers"][index].copy()
            if layer["type"] == "particles":
                used = {q["seed"] for q in d["layers"] if q["type"]=="particles"}
                layer["seed"] = next(i for i in range(len(used)+1) if i not in used)
            name = layer["name"]+" copy"
            while name in self.layer["values"]:
                name += "+"
            index += 1
            d["layers"].insert(index, dict(layer, name=name))
        try:
            validate(d)
        except ValueError as e:
            self.status.set(str(e))
            return
        self.history.append(self.design)
        self.load(d)
        if action == "preset":
            self.highlight(d)
        self.layer.current(index)
        self.locate()
        self.status.set(f'水平角 {d["yaw"]}°  /  {self.layer.get()}')
        if action == "lock":
            self.status.set(f"粒子の散り方を {len(changes)} 層で固定しました。JSON保存で書き込みます")

    def apply(self):
        try:
            d = validate(json.loads(self.editor.get("1.0", "end")))
            if d != self.design:
                self.history.append(self.design)
                self.load(d, False)
            self.status.set("反映済み")
            return True
        except (ValueError, RecursionError) as e:
            self.status.set(str(e))
            return False

    def undo(self):
        self.merge = None
        if self.history:
            self.load(self.history.pop())
            self.status.set("前の設計に戻しました")

    def file_bytes(self):
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    def watch(self):
        self.reload()
        self.root.after(750, self.watch)

    def reload(self, manual=False):
        try:
            data = self.file_bytes()
            if not manual and data == self.seen:
                return
            self.seen = data
            if data is None:
                self.status.set("effect.json がありません。JSON保存で新規作成できます")
                return
            d = validate(json.loads(data.decode("utf-8-sig")))
            if not manual and d == self.saved:
                self.snapshot = data
                self.status.set("保存済みの設計と一致しています")
                return
            if not manual and (self.design != self.saved or
                               self.editor.get("1.0","end-1c") != self.applied_text):
                self.status.set("外部更新あり。編集を保持中です。再読込で外部版を表示し、戻すで編集中の案に戻れます")
                return
            if manual and not self.apply():
                return
            if d != self.design:
                previous = self.design
                self.load(d)
                self.history.append(previous)
                self.hidden.clear()
            self.saved, self.snapshot = d, data
            self.status.set("effect.json を再読込しました。変更は「戻す」で取り消せます")
        except (OSError, ValueError, RecursionError) as e:
            self.status.set(f"再読込を保留しました。{e}")

    def store(self):
        if not self.apply():
            return
        tmp = None
        try:
            data = (json.dumps(self.design, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
            with NamedTemporaryFile(dir=self.out,delete=False) as f:
                tmp = Path(f.name)
                f.write(data)
            current = self.file_bytes()
            if current is not None and current != self.snapshot:
                self.status.set("外部更新のため保存を中止しました。再読込で確認してください")
                return
            if current is None:
                # 新規作成中に別の編集者が保存した場合は失敗させる。
                if sys.platform == "win32":
                    tmp.rename(self.path)
                else:
                    self.path.hardlink_to(tmp)
            else:
                tmp.replace(self.path)
            self.saved = self.design
            self.snapshot = self.seen = data
            self.status.set(str(self.path))
        except (OSError, ValueError) as e:
            self.status.set(str(e))
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def live(self):
        if not self.apply():
            return
        try:
            args = [sys.executable,"-m","halo","vfx","-","--live"]
            if self.crater.get():
                args.append("--crater")
            proc = subprocess.Popen(args,
                                    cwd=ROOT,stdin=subprocess.PIPE)
            with proc.stdin:
                proc.stdin.write(json.dumps(self.design, ensure_ascii=False).encode("utf8"))
        except OSError as e:
            self.status.set(str(e))
            return
        def check():
            if proc.poll() is None:
                self.root.after(500,check)
            elif proc.returncode:
                self.status.set("3D再生に失敗しました。起動元のエラーを確認してください")
        keys = "、F/Gで横風" if self.cuda.get() else ""
        self.status.set("別窓で3D再生。左ドラッグで回転、Bで遮蔽板、Spaceで一時停止"+keys)
        check()

    def export(self):
        if self.job and self.job[0] == "export":
            return
        if self.apply():
            if self.playing:
                self.toggle()
            self.status.set("シート出力中…")
            self.job = ("export", self.pool.submit(bake, self.design, self.out))
            self.dirty = True

    def toggle(self):
        self.playing = not self.playing
        self.play.config(text="停止" if self.playing else "再生")

    def skip(self, step):
        self.frame.set((self.frame.get()+step)%self.design["frames"])
        self.refresh()

    def refresh(self):
        self.dirty = True
        self.draw_track()
        self.panel.sync()
        self.info.set(f'{self.frame.get()+1:03} / {self.design["frames"]:03}     {self.design["fps"]} fps')

    def show(self, rgba):
        bg = np.array([245]*3 if self.white.get() else [9, 10, 13])
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgba if rgba.shape[2]==3 else over(bg, rgba)))
        self.image.config(image=self.photo)

    def poll(self):
        lit = self.lit.get()
        key = (self.frame.get(), self.clay.get(), lit, lit and self.white.get())
        if self.job and self.job[1].done():
            task, future, *args = self.job
            self.job = None
            try:
                result = future.result()
                if task == "export":
                    self.status.set(f"出力済み {self.out}   端にかかったコマ {len(result['edge_frames'])} 枚"
                                    +"".join("   "+x for x in result["warnings"]))
                elif task == "check":
                    self.found(result, args[0])
                elif task == "first":
                    if args[0] is self.sim and self.painter.R is None:
                        self.show(result)                 # 描画の準備ができるまでは、透過シートの絵を見せる
                        self.root.update_idletasks()
                    self.ready = self.dirty = True
                    if self.painter.R is None:
                        self.status.set("光と歪みの描画を準備中。それまでは透過シートの絵を表示します")
                elif args[0] is self.sim:
                    if len(self.cache) >= 72:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[args[1]] = result
                    if self.status.get().startswith("光と歪みの描画を準備中"):
                        self.status.set("左で確認、右で編集。Ctrl + Enter で反映")
                    self.dirty = True
            except Exception as e:
                self.status.set(str(e))
                if task == "preview" and args[1][2]:         # 3Dの描画が使えない端末では、透過シートの絵へ戻す
                    self.lit.set(False)
                    self.dirty = True
                    self.status.set(f"光と歪みを描けません。透過シートの絵を表示します。{e}")
                elif self.playing:
                    self.toggle()
        if self.job is None and self.dirty:
            self.dirty = False
            if key in self.cache:
                self.show(self.cache[key])
                self.next_time = time.monotonic()+1/self.design["fps"]
            elif lit and self.ready:
                future = self.pool.submit(self.painter.draw, self.sim, key[0]/self.design["fps"], (440,440), key[1], key[3])
                self.job = ("preview", future, self.sim, key)
            else:
                future = self.pool.submit(render, self.sim, key[0]/self.design["fps"], size=(440,440), clay=key[1])
                self.job = ("first" if lit else "preview", future, self.sim, key)
        if self.job is None and self.playing and time.monotonic() >= self.next_time:
            self.skip(1)
        self.root.after(8, self.poll)

    def close(self):
        if self.job and self.job[0] == "export":
            self.status.set("シート出力中です。完了後に閉じてください")
            return
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def edit(d, out, original=None, shelf=False):
    root = tk.Tk()
    desk = Desk(root, d, out, original)
    if shelf:                                            # 作り始めは、ひな形の棚を開いておく
        root.after(300, desk.panel.recipes)
    root.mainloop()
