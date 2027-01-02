"""World Studio の操作窓。マウスでも入力欄でも同じ JSON 命令を発行する。"""
import json
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from ..core import mac_tk
from ..i18n import t as _t, get_lang as _get_lang
from ..land_tools import Sketch
from . import PRESETS
from .model import Studio, catalog, parse
from .render import StudioView, trace, preview, measure

BG, PANEL, LIGHT = "#10171c", "#1b262e", "#2b3b45"
INK, FAINT, MINT = "#eef4f6", "#b1c2cc", "#71dec1"
TOOLS = ["盛る", "削る", "平坦化", "川", "道路", "樹木", "低木", "草", "岩", "散布消去", "除外", "建物"]
TOOL_KEY = {
    "盛る": "raise", "削る": "lower", "平坦化": "flatten", "川": "river", "道路": "road",
    "樹木": "tree", "低木": "bush", "草": "grass", "岩": "rock",
    "散布消去": "erase", "除外": "exclude", "建物": "building",
}
TOOL_LABELS_EN = {
    "raise": "Raise", "lower": "Lower", "flatten": "Flatten", "river": "River", "road": "Road",
    "tree": "Tree", "bush": "Bush", "grass": "Grass", "rock": "Rock",
    "erase": "Erase", "exclude": "Exclude", "building": "Building",
}
TOOL_LABELS_JA = {v: k for k, v in TOOL_KEY.items()}
TOOL_ALIASES = {}
for _ja, _key in TOOL_KEY.items():
    TOOL_ALIASES[_ja] = _key
    TOOL_ALIASES[_key] = _key
    TOOL_ALIASES[TOOL_LABELS_EN[_key]] = _key
    TOOL_ALIASES[TOOL_LABELS_EN[_key].lower()] = _key
KINDS = {"樹木": "tree", "低木": "bush", "草": "grass", "岩": "rock"}
KIND_KEYS = {"tree", "bush", "grass", "rock"}


def _canonical_tool(tool):
    """日本語名・英語名・内部キーのいずれからでも正規ツールキーへ変換。"""
    if tool in TOOL_ALIASES:
        return TOOL_ALIASES[tool]
    low = str(tool).strip().lower()
    return TOOL_ALIASES.get(low, tool)


def _tool_display(tool):
    key = _canonical_tool(tool)
    if key in TOOL_LABELS_EN:
        return _t(TOOL_LABELS_JA[key], TOOL_LABELS_EN[key])
    return str(tool)


Button = mac_tk.button(tk)


def button(parent, label, action, accent=False):
    return Button(parent, text=label, command=action, bg=MINT if accent else LIGHT,
                  fg=BG if accent else INK, activebackground=MINT, activeforeground=BG,
                  relief="flat", bd=0, padx=9, pady=5, cursor="hand2")


def line(parent, title=None):
    f = tk.Frame(parent, bg=parent["bg"])
    f.pack(fill="x", pady=3)
    if title:
        tk.Label(f, text=title, fg=FAINT, bg=f["bg"], anchor="w").pack(side="left")
    return f


def entry(f, default, width=5):
    x = tk.Entry(f, bg=BG, fg=INK, insertbackground=MINT, width=width, relief="flat")
    x.insert(0, str(default))
    x.pack(side="left", padx=4, ipady=4)
    return x


def combo(f, values, width=10):
    x = ttk.Combobox(f, values=values, state="readonly", width=width)
    x.current(0)
    x.pack(side="left", padx=3)
    return x


def gesture(tool, points, radius, value, density):
    key = _canonical_tool(tool)
    if key in KIND_KEYS:
        return dict(op="scatter", points=points, radius=radius, kind=key, density=density)
    if key in ("erase", "exclude"):
        return dict(op="erase" if key == "erase" else "exclude", points=points, radius=radius)
    if key == "building":
        return dict(op="building", origin=points[-1])
    if key in ("river", "road"):
        if len(points) < 2:
            raise ValueError(_t("始点から終点まで左ドラッグしてください", "Left-drag from start to end point"))
        if key == "road":
            return dict(op="road", points=points, width=radius, max_grade=.45)
        return dict(op="river", points=points, width=radius)
    return dict(op="terrain", points=points, radius=radius, mode="level" if key == "flatten" else "lift",
                value=value if key == "flatten" else abs(value) * (-1 if key == "lower" else 1))


class Window:
    def __init__(self, root, ed):
        self.root, self.ed = root, ed
        root.title("World Studio  /  " + ed.folder.name)
        root.configure(bg=BG)
        root.minsize(920, 725)
        root.geometry("1200x760")
        mac_tk.closing(root, self.close)
        mac_tk.shortcut(root, "s", lambda e:self.guard(self.save))
        self.view = StudioView(ed)
        self.live = self.next_sample = None
        self.live_on = self.person = False
        self.held_keys=set()
        self.sketch = Sketch(self.view)
        self.pending = None
        self.stroke = []
        self.status = tk.StringVar(value=_t(
            "左ドラッグで編集　右で回転　中央で移動　ホイールで拡大",
            "Left-drag to edit  |  Right-drag orbit  |  Middle-drag pan  |  Wheel zoom",
        ))
        top = tk.Frame(root, bg=BG, padx=12, pady=8)
        top.pack(fill="x")
        tk.Label(top, text="WORLD  STUDIO", font=("Segoe UI", 14, "bold"), bg=BG, fg=MINT).pack(side="left", padx=8)
        for label, fn, is_accent in [
            (_t("元に戻す", "Undo"), lambda: self.execute({"op": "undo"}), False),
            (_t("やり直す", "Redo"), lambda: self.execute({"op": "redo"}), False),
            (_t("視点を戻す", "Home"), self.home, False),
            (_t("視点を記録", "Set Cam"), lambda: self.execute(self.view.camera()), False),
            (_t("無地", "Clay"), self.clay, False),
            (_t("地形LOD", "LOD"), self.lod, False),
            (_t("保存", "Save"), self.save, True),
        ]:
            button(top, label, lambda f=fn: self.guard(f), is_accent).pack(side="left", padx=3)
        self.live_button = button(top, _t("ライブPT", "Live PT"), lambda: self.guard(lambda: self.toggle_live(False)))
        self.live_button.pack(side="left", padx=3)
        self.person_button = button(top, _t("人物PT", "Actor PT"), lambda: self.guard(lambda: self.toggle_live(True)))
        self.person_button.pack(side="left", padx=2)
        button(top, _t("歩行", "Walk"), lambda: self.guard(self.walk)).pack(side="left", padx=3)
        self.badge = tk.Label(top, bg=BG, fg=FAINT)
        self.badge.pack(side="right")
        try:
            from ..ui import theme as _theme
            _theme.license_bar(root, pack=True)
        except ImportError:
            pass
        tk.Label(root, textvariable=self.status, anchor="w", padx=16, pady=7, bg=LIGHT, fg=INK).pack(side="bottom", fill="x")
        controls = tk.Frame(root, bg=PANEL, width=310, padx=14, pady=8)
        controls.pack(side="right", fill="y")
        controls.pack_propagate(False)
        self.canvas = c = tk.Canvas(root, bg="#0c1216", highlightthickness=0, cursor="crosshair")
        c.pack(fill="both", expand=True)
        line(controls, _t("01    地形・配置     /     左ドラッグ", "01    TERRAIN & PLACE  /  Left-drag"))
        palette = line(controls)
        self.buttons = {}
        for i, tool in enumerate(TOOLS):
            b = button(palette, _tool_display(tool), lambda t=tool: self.select(t))
            b.grid(row=i//3, column=i%3, padx=2, pady=2, sticky="ew")
            palette.columnconfigure(i%3, weight=1, uniform="tools")
            self.buttons[tool] = b
        self.select(TOOLS[0])
        f = line(controls, _t("半径・道幅 m", "Radius / Width m"))
        self.radius = entry(f, 2)
        tk.Label(f, text=_t("高さ m", "Height m"), bg=PANEL, fg=FAINT).pack(side="left")
        self.value = entry(f, .4)
        f = line(controls, _t("密度 / ㎡", "Density / m²"))
        self.density = entry(f, .3)
        tk.Label(f, text=_t("護岸", "Wall"), bg=PANEL, fg=FAINT).pack(side="left")
        self.wall = combo(f, [_t("なし", "None"), _t("左岸", "Left"), _t("右岸", "Right"), _t("両岸", "Both")], 6)
        self.wall.current(catalog()["wall"].index(ed.raw["world"].get("river", {}).get("wall", "none")))
        f = line(controls, _t("02    季節・時刻", "02    SEASON & TIME"))
        self.season = combo(f, [_t("春", "Spring"), _t("夏", "Summer"), _t("秋", "Autumn"), _t("冬", "Winter")], 6 if _get_lang() == "en" else 4)
        self.weather = combo(f, [_t("晴れ", "Clear"), _t("雨", "Rain"), _t("雪", "Snow")], 6)
        f = line(controls, _t("開始時刻", "Start Hour"))
        self.hour = entry(f, (ed.weather or {}).get("start", 12))
        self.sync_weather()
        button(f, _t("天候を反映", "Apply Sky"), lambda: self.guard(self.change_weather)).pack(side="right")
        f = line(controls, _t("経過日数", "Elapsed Days"))
        self.days = entry(f, 30)
        button(f, _t("生長を計算", "Simulate"), lambda: self.guard(lambda: self.execute(dict(op="grow", days=float(self.days.get()))))).pack(side="right")
        f = line(controls, _t("03    命令", "03    COMMANDS"))
        self.example = combo(f, list(catalog()["examples"]), 11)
        button(f, _t("例を挿入", "Insert"), lambda: self.show(catalog()["examples"][self.example.get()])).pack(side="right")
        self.source = tk.Text(controls, height=4, bg=BG, fg=INK, insertbackground=MINT, wrap="char",
                              undo=True, bd=0, padx=6, pady=6)
        self.source.pack(fill="x", pady=3)
        self.source.insert("1.0", _t(catalog()["text"][0], "raise terrain 1.5m radius 4m at (0,0)"))
        f = line(controls, _t("日本語・JSON", "NL / JSON"))
        button(f, _t("実行", "Run"), lambda: self.guard(self.run_input), True).pack(side="right")
        button(f, _t("コピー", "Copy"), self.copy).pack(side="right", padx=5)
        button(f, _t("AI案", "AI Plan"), lambda: self.guard(self.suggest)).pack(side="right")
        f = line(controls, _t("04    出力", "04    OUTPUT"))
        self.backend = combo(f, ["auto", "cpu", "dxr"], 6)
        self.backend.bind("<<ComboboxSelected>>", lambda e: self.restart_live())
        self.spp = entry(f, 4, 3)
        tk.Label(f, text="spp", bg=PANEL, fg=FAINT).pack(side="left")
        self.bounces = entry(f, 2, 3)
        self.bounces.bind("<Return>", lambda e: self.restart_live())
        tk.Label(f, text=_t("反射", "Bounces"), bg=PANEL, fg=FAINT).pack(side="left")
        f = line(controls, _t("画像", "Image"))
        self.width, self.height = entry(f, 640), entry(f, 360)
        self.clean = tk.BooleanVar()
        tk.Checkbutton(f, text=_t("ノイズ除去", "Denoise"), variable=self.clean, bg=PANEL, fg=INK, selectcolor=LIGHT,
                       activebackground=PANEL, activeforeground=MINT).pack(side="left")
        f = line(controls)
        for label, n in [("PNG", None), (_t("直接光", "Direct"), 0), (_t("パス追跡", "Path Trace"), 1)]:
            button(f, label, lambda k=n: self.guard(lambda: self.export(k))).pack(side="left", padx=2)
        button(f, _t("計測", "Bench"), lambda: self.guard(self.measure)).pack(side="left", padx=2)
        c.bind("<Configure>", lambda e:self.schedule())
        c.bind("<KeyPress>",lambda e:self.key(e,True))
        c.bind("<KeyRelease>",lambda e:self.key(e,False))
        c.bind("<FocusOut>",lambda e:self.held_keys.clear())
        c.bind("<Button-1>", self.begin)
        c.bind("<B1-Motion>", self.drag)
        c.bind("<ButtonRelease-1>", lambda e:self.guard(lambda:self.end(e)))
        mac_tk.camera(c, self.rotate_start, self.rotate)
        mac_tk.wheel(c, self.zoom)
        root.bind("<Escape>", lambda e:self.cancel())
        self.schedule()

    def guard(self, fn):
        try:
            fn()
        except (OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
            self.status.set("確認してください    " + str(e))

    def select(self, tool):
        canon = _canonical_tool(tool)
        ja_name = TOOL_LABELS_JA.get(canon, tool)
        self.tool = ja_name
        for name, b in self.buttons.items():
            b.configure(bg=MINT if ja_name == name else LIGHT, fg=BG if ja_name == name else INK)

    def schedule(self):
        if self.next_sample is not None:
            self.root.after_cancel(self.next_sample)
            self.next_sample = None
        if self.pending is None:
            self.pending = self.root.after_idle(lambda:self.guard(self.draw))

    def release_live(self):
        if self.live:
            reset=self.live.motion is not None
            self.live.close()
            self.live = None
            if reset: self.view.reset()

    def walk(self):
        from .walk import start
        if self.live_on:
            self.toggle_live()
        self.root.withdraw()
        try:
            start(self.ed)
        finally:
            self.root.deiconify()
            self.view.reset()
            self.schedule()

    def restart_live(self):
        self.release_live()
        self.schedule()

    def key(self,event,down):
        k=event.keysym.upper()
        if self.person and down and k in ("F","G","N") and self.live and self.live.motion:
            from .party import FACES
            m=self.live.motion
            if k=="F":m.face=FACES[(FACES.index(m.face)+1)%len(FACES)]
            elif m.guests:
                if k=="N":self.guest_index=(self.guest_index+1)%len(m.guests)
                else:
                    p=m.guests[self.guest_index]
                    p.face=FACES[(FACES.index(p.face)+1)%len(FACES)]
            self.adjust_face=True
            self.schedule()
        if self.person and k in ("W","A","S","D","I","J","K","L"):
            if down:
                self.held_keys.add(k)
                self.schedule()
            else:
                self.held_keys.discard(k)

    def toggle_live(self,person=None):
        if not self.live_on and (self.ed.lod or self.view.clay):
            raise ValueError("無地と地形LODを解除してください")
        self.live_on = not self.live_on or (person is not None and person!=self.person)
        self.person=bool(self.live_on and person)
        self.held_keys.clear()
        if self.person:
            self.canvas.focus_set()
            self.guest_index=0
            self.adjust_face=False
            self.last_motion=perf_counter()
        for b,on in [(self.person_button,self.person),(self.live_button,self.live_on and not self.person)]:
            b.configure(bg=MINT if on else LIGHT,fg=BG if on else INK)
        self.restart_live()

    def sample(self, size):
        from .live import LivePath
        if self.live is None or self.live.world is not self.ed.world:
            self.release_live()
            self.guest_index=0
            self.live = LivePath(self.ed, self.backend.get(),self.person)
            self.status.set(("人物PT    WASD 主人公 / IJKL 同行者 / F・G 表情 / N 切替    " if self.person else "ライブPT    ") + self.live.backend + "    静止中は積算、移動でリセット" +
                            ("    DXR代替 " + self.live.reason if self.live.reason else ""))
        self.view.size = size
        scale = min(1., (640 if self.live.device else 160)/max(size))
        resolution = tuple(max(1,round(x*scale)) for x in size)
        if self.person:
            now=perf_counter()
            if self.held_keys or self.adjust_face:
                m=self.live.motion
                actions={0:dict(keys="".join(sorted(self.held_keys & set("WASD"))))}
                if m.guests:
                    actions[self.guest_index+1]=dict(keys="".join(
                        c for k,c in zip("IJKL","WASD") if k in self.held_keys))
                self.live.advance(actions,max(1/120,min(.05,now-self.last_motion)))
                self.adjust_face=False
                self.status.set("人物PT   WASD / F  "+m.face+"    "+"   ".join(
                    ("▶ " if i==self.guest_index else "")+f"{i+1}  {p.face}  {p.z:.2f}m"
                    for i,p in enumerate(m.guests)))
            self.last_motion=now
        rgb = self.live.draw(self.view, resolution, int(self.bounces.get()))
        return Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)

    def draw(self):
        self.pending = None
        c = self.canvas
        size = c.winfo_width(), c.winfo_height()
        if min(size) < 32:
            return
        start = perf_counter()
        if self.live_on:
            try:
                image = self.sample(size)
            except (ValueError, RuntimeError, OSError):
                self.toggle_live()
                raise
            # 次の標本の前にマウスとキーの操作を処理する。
            if self.live.count < 4096:
                self.next_sample = self.root.after(8, self.schedule)
        else:
            image = Image.fromarray(self.view.draw(size))
        ms = (perf_counter() - start) * 1000
        self.photo = ImageTk.PhotoImage(image, master=c)
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        w = self.ed.world
        summary = getattr(w, "studio", {})
        label = f"{self.live.count} spp   " if self.live_on else ""
        self.badge.config(text=("未保存   " if self.ed.unsaved else "") + label + f"描画 {ms:.1f} ms")
        if self.ed.lod:
            m = self.ed.lod.metrics()
            info = f"地形のみ   LOD {list(m['lod_counts'].values())}   {m['resident_bytes']/1024:.1f} KiB"
        else:
            info = (f"{w.stats['triangles']:,} 面    橋 {len(w.bridges)}    "
                    f"散布 {sum(summary.get('counts', {}).values())}    建物 {summary.get('buildings', 0)}    "
                    f"{summary.get('days', 0):g} 日")
        c.create_rectangle(12, 12, 396, 43, fill=BG, outline="")
        c.create_text(24, 27, anchor="w", text=info, fill=INK)
        if not self.ed.lod:
            for zone in getattr(w, "studio_zones", []):
                if zone["kind"] == "circle":
                    a = np.linspace(0, 2*np.pi, 48)
                    p = zone["center"] + zone["radius"] * np.c_[np.cos(a), np.sin(a)]
                else:
                    p = np.array(zone["points"])
                    if zone["kind"] == "polygon":
                        p = np.vstack([p, p[0]])
                self.overlay(p, "#f4af63")

    def overlay(self, p, color, tag="zone"):
        xy = np.asarray(p)
        z = self.ed.world.ground.surface(*xy.T)
        screen = self.view.project(np.c_[xy, z])
        if np.abs(screen).max() < 1e5:
            self.canvas.create_line(*screen.ravel(), fill=color, width=2, dash=(5, 3), tags=tag)

    def cancel(self):
        self.stroke = []
        self.canvas.delete("brush")

    def begin(self, e):
        self.cancel()
        if self.person:
            self.canvas.focus_set()
            return
        if self.ed.lod:
            self.status.set("地形LODをもう一度押すと編集に戻ります")
            return
        self.drag(e)

    def drag(self, e):
        if self.person:return
        if self.ed.lod:
            return
        hit = self.sketch.hit((e.x, e.y))
        if hit is None:
            return
        p = np.round(hit[:2], 3)
        step = 1.5 if _canonical_tool(self.tool) in ("river", "road") else .35
        if self.stroke and np.linalg.norm(p - self.stroke[-1]) < step:
            return
        if len(self.stroke) < 64:
            self.stroke.append(p.tolist())
        self.canvas.delete("brush")
        if len(self.stroke) > 1:
            self.overlay(self.stroke, MINT, "brush")
        self.canvas.create_oval(e.x-5, e.y-5, e.x+5, e.y+5, fill=MINT, tags="brush")

    def end(self, e):
        if self.person:return
        if not self.stroke:
            return
        self.drag(e)
        points = self.stroke
        self.cancel()
        cmd = gesture(self.tool, points, float(self.radius.get()), float(self.value.get()), float(self.density.get()))
        if cmd["op"] == "river":
            cmd.update(wall=catalog()["wall"][self.wall.current()])
        self.execute(cmd)

    def rotate_start(self, e):
        self.prev = e.x, e.y, e.num

    def rotate(self, e):
        x, y, n = self.prev
        dx, dy = e.x-x, e.y-y
        v = self.view
        if n == 3:
            v.yaw = (v.yaw + dx*.35 + 180) % 360 - 180
            v.pitch = float(np.clip(v.pitch+dy*.3, -15, 85))
        else:
            _, m, proj = v.matrices()
            v.target += (m[1,:3]*dy-m[0,:3]*dx) * (2*v.distance/v.size[1]/proj[1,1])
        self.prev = e.x, e.y, n
        self.schedule()

    def zoom(self, e):
        self.view.distance = float(np.clip(self.view.distance * .88**(e.delta/120), .5, 200))
        self.schedule()

    def clay(self):
        if self.live_on:
            self.toggle_live()
        self.view.clay = not self.view.clay
        self.schedule()

    def home(self):
        self.view.home()
        self.schedule()

    def lod(self):
        if self.ed.lod:
            self.ed.lod = None
            self.view.reset()
            self.schedule()
        else:
            self.execute(dict(op="lod", position=self.view.target[:2].tolist(), yaw=self.view.yaw))

    def change_weather(self):
        season_ja = ["春", "夏", "秋", "冬"][self.season.current()]
        weather_ja = ["晴れ", "雨", "雪"][self.weather.current()]
        q = parse(season_ja + "の" + weather_ja)
        self.execute(dict(q, start=float(self.hour.get())))

    def sync_weather(self):
        q = self.ed.weather or {}
        self.season.current(["spring", "summer", "autumn", "winter"].index(q.get("season", "spring")))
        events = q.get("events", [])
        kind = events[0]["type"] if events else None
        self.weather.current({"rain":1, "snow":2}.get(kind, 0))
        self.hour.delete(0, "end")
        self.hour.insert(0, str(q.get("start", 12)))

    def run_input(self):
        self.execute(parse(self.source.get("1.0", "end-1c"),self.ed))

    def suggest(self):
        from concurrent.futures import ThreadPoolExecutor
        from .language import propose
        if getattr(self, "waiting", False):
            raise ValueError("AIが編集中の指示を確認しています")
        text = self.source.get("1.0","end-1c")
        target = self.ed.world
        self.waiting = True
        self.status.set("編集案を作成中…")
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(propose,self.ed,text)
        pool.shutdown(wait=False)
        def check():
            if not future.done():
                self.root.after(150,poll)
                return
            self.waiting = False
            if target is not self.ed.world or text != self.source.get("1.0","end-1c"):
                self.status.set("場面か入力が変わったため、古い案は破棄しました")
                return
            self.show(future.result())
            self.status.set("編集案です。数値と対象を確認してから「実行」を押してください")
        def poll():
            self.guard(check)
        self.root.after(150,poll)

    def show(self, row):
        if isinstance(row, dict) and row.get("op") in catalog()["examples"]:
            self.example.set(row["op"])
        self.source.delete("1.0", "end")
        self.source.insert("1.0", json.dumps(row, ensure_ascii=False))

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.source.get("1.0", "end-1c"))

    def execute(self, row):
        self.show(row)
        self.status.set("地形と配置を計算中…")
        self.root.update_idletasks()
        self.ed.apply(row)
        if self.live_on and self.ed.lod:
            self.toggle_live()
        self.view.reset()
        ops = {q["op"] for q in (row if isinstance(row, list) else [row])}
        if ops & {"camera", "undo", "redo"}:
            self.home()
        if ops & {"climate", "undo", "redo"}:
            self.sync_weather()
        if ops & {"river", "undo", "redo"}:
            wall = self.ed.raw["world"].get("river", {}).get("wall", "none")
            self.wall.current(catalog()["wall"].index(wall))
        road = next((q for q in self.ed.last if "road_m" in q), None)
        message = (f"道路 {road['road_m']:.1f} m   最大勾配 {road['max_grade']:.1%}   橋 {len(self.ed.world.bridges)} 本"
                   if road else "反映しました")
        self.status.set(message + "    " + "  ".join(self.ed.world.notes[:1]))
        self.schedule()

    def save(self):
        self.ed.save()
        self.status.set("保存しました    " + str(self.ed.folder))
        self.schedule()

    def current(self):
        from copy import copy, deepcopy
        ed = copy(self.ed)
        ed.raw = deepcopy(ed.raw)
        cam = self.view.camera()
        cam.pop("op")
        ed.edit("camera", cam)
        return ed, [int(self.width.get()), int(self.height.get())]

    def measure(self):
        self.status.set("30枚を計測中…")
        self.root.update_idletasks()
        r = measure(*self.current())
        self.status.set(f"描画・読み戻し 30枚   中央値 {r['median_ms']} ms   95%点 {r['p95_ms']} ms   {r['fps']} fps")

    def export(self, bounces):
        if self.ed.lod and bounces is not None:
            raise ValueError("地形LODを解除してください")
        path = filedialog.asksaveasfilename(parent=self.root, title="新しい出力名", defaultextension=".png" if bounces is None else "")
        if not path:
            return
        self.status.set("現在の視点を出力中…")
        self.root.update_idletasks()
        ed, size = self.current()
        if bounces is None:
            preview(ed, path, size)
            self.status.set("PNG    " + path)
        else:
            n = int(self.bounces.get()) if bounces else 0
            r = trace(ed, path, size, self.backend.get(), int(self.spp.get()), n, self.clean.get())
            self.status.set(f"{r['last']['backend']}    {r['seconds']} 秒    {path}")

    def close(self):
        if self.ed.unsaved:
            question = "変更を保存しますか？" if self.ed.dirty else "取り消し・やり直しの履歴を保存しますか？"
            answer = messagebox.askyesnocancel("World Studio", question, parent=self.root)
            if answer is None:
                return
            if answer:
                try:
                    self.ed.save()
                except (OSError, ValueError) as e:
                    self.status.set(str(e))
                    return
        self.release_live()
        self.root.destroy()


def launch(ed=None):
    root = tk.Tk()
    root.title("World Studio")
    root.configure(bg=BG)
    if ed:
        Window(root, ed)
    else:
        panel = tk.Frame(root, bg=BG, padx=28, pady=24)
        panel.pack()
        tk.Label(panel, text="WORLD  STUDIO", font=("Segoe UI", 20, "bold"), bg=BG, fg=MINT).pack(pady=12)
        f = line(panel, _t("環境", "Preset"))
        kind = combo(f, PRESETS)
        seed = entry(line(panel, _t("シード", "Seed")), 21)
        density = entry(line(panel, _t("密度  0.25〜2", "Density  0.25-2")), .25)
        playable = tk.BooleanVar()
        tk.Checkbutton(panel, text=_t("人物操作を追加", "Add playable actor"), variable=playable, bg=BG,
                       fg=INK, selectcolor=LIGHT, activebackground=BG, activeforeground=MINT).pack(pady=6)
        def choose(new):
            from ..core import projects as _projects
            init_dir = str(_projects.dialog_initial_dir(for_new=new))
            folder = filedialog.askdirectory(parent=root, initialdir=init_dir, title="空の保存先を選択（エンジン外部）" if new else "作品フォルダを開く")
            if not folder:
                return
            try:
                studio = Studio(folder, kind.get(), int(seed.get()), float(density.get()), playable.get()) if new else Studio(folder)
                Window(root, studio)
                panel.destroy()
            except (OSError, ValueError, RuntimeError, ImportError) as e:
                messagebox.showerror("World Studio", str(e), parent=root)
        f = line(panel)
        button(f, _t("作品を開く", "Open Project"), lambda: choose(False)).pack(side="left")
        button(f, _t("新規作成", "New World"), lambda: choose(True), True).pack(side="right")
    root.mainloop()
