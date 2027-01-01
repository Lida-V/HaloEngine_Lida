# Copyright (c) 2026 Lida
"""MP27・28。Motion Studio から開く3D編集の窓。操作はすべて live.Live の編集の記録になる。"""
from copy import deepcopy
from pathlib import Path
import threading
from time import perf_counter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from ..core import mac_tk
from ..ui import theme as T
from ..ui.widgets import HaloButton, HaloSection, HaloSegment, ViewportFrame
from . import dance, design, direct, fingers
from .direct import JOINTS, LABEL, Refused, TIPS

PARTS = [("Hand.R", "右手"), ("Hand.L", "左手"), ("Foot.R", "右足"), ("Foot.L", "左足"), ("Pelvis", "腰"), ("gaze", "視線")]
VIEWS = [("本番", None), ("正面", 0), ("斜め", 45), ("横", 90), ("後ろ", 180)]
AXES = [((224, 100, 100), "左右"), ((114, 196, 154), "前後"), ((184, 208, 245), "高さ")]
CHAINS = [["Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head"]] + [
    ["UpperChest"]+[f"{k}.{s}" for k in ("Shoulder", "UpperArm", "Forearm", "Hand")] for s in "LR"] + [
    ["Pelvis"]+[f"{k}.{s}" for k in ("UpperLeg", "LowerLeg", "Foot", "Toes")] for s in "LR"]
NOW, OLD, SELECT, BAD = (226, 184, 107), (184, 208, 245), (255, 255, 255), (224, 100, 100)
PICK = 20
BEATS = 24          # 踊りのとき、時間軸の下へ足す拍の段の高さ


class Screen:
    """絵を窓へ出す。Windows では GDI で直接写し、ほかでは Tk の画像を使う"""
    def __init__(self, widget):
        self.w, self.img, self.photo, self.item, self.later = widget, None, None, None, None
        try:
            import ctypes
            from ctypes import wintypes
            self.u, self.g = ctypes.windll.user32, ctypes.windll.gdi32
            self.u.GetDC.argtypes, self.u.GetDC.restype = [wintypes.HWND], wintypes.HDC
            self.u.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
            self.g.SetDIBitsToDevice.argtypes = [wintypes.HDC]+[ctypes.c_int]*2+[wintypes.DWORD]*2+[ctypes.c_int]*2+[wintypes.UINT]*2+[ctypes.c_void_p]*2+[wintypes.UINT]
            class Header(ctypes.Structure):
                _fields_ = [("size", wintypes.DWORD), ("w", wintypes.LONG), ("h", wintypes.LONG), ("planes", wintypes.WORD), ("bits", wintypes.WORD)] + [
                    (k, wintypes.DWORD) for k in ("comp", "bytes", "x", "y", "used", "important")]
            self.header, self.ref = Header, ctypes.byref
        except (ImportError, AttributeError):
            self.g = None
        widget.bind("<Expose>", lambda e: self.paint(), add="+")

    def show(self, img):
        if self.g:
            import cv2
            self.img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            self.img = img
        self.paint()

    def again(self):
        self.later = None
        self.paint(False)

    def paint(self, twice=True):
        if self.img is None or not self.w.winfo_exists():
            return
        h, w = self.img.shape[:2]
        if self.g:
            head = self.header(40, w, -h, 1, 24)
            hwnd = self.w.winfo_id()
            dc = self.u.GetDC(hwnd)
            self.g.SetDIBitsToDevice(dc, 0, 0, w, h, 0, 0, 0, h, self.img.ctypes.data, self.ref(head), 0)
            self.u.ReleaseDC(hwnd, dc)
            if twice and self.later is None:        # Tk は手が空いたときに背景を塗る。その後でもう一度出さないと、絵が消える
                self.later = self.w.after_idle(self.again)
        else:
            from PIL import Image, ImageTk
            self.photo = ImageTk.PhotoImage(Image.fromarray(self.img), master=self.w)
            self.w.delete("all")
            self.w.create_image(0, 0, image=self.photo, anchor="nw")


class Editor(tk.Toplevel):
    def __init__(self, root, project, plan, frame=0, done=None):
        super().__init__(root)
        self.done, self.start = done, frame
        self.live = self.trial = self.fail = self.drag = self.playing = self.checking = None
        self.pending, self.auto = None, False
        self.f, self.view, self.clay, self.ghost = 0, dict(yaw=35, pitch=8, distance=3.4), False, True
        self.near = False
        self.camera_mode = "斜め"
        self.stats = dict(lag=[], skipped=0, shown=0)
        self.title("3D 編集  │  Motion Studio")
        self.geometry("1280x800")
        self.minsize(1080, 680)
        self.protocol("WM_DELETE_WINDOW", self.close)
        T.style_toplevel(self)
        T.apply(self)
        self.message = tk.StringVar(self, value="作品と動きを計算しています。描画の準備が済むと操作できます")
        self.build()
        self.box = {}
        def work():
            try:
                from .live import Live
                live = Live(project, plan, progress=lambda m: self.box.update(note=m))
                self.box["live"] = live
            except Exception as err:
                self.box["error"] = err
        self.thread = threading.Thread(target=work, daemon=True)
        self.began = perf_counter()
        self.thread.start()
        self.after(100, self.wait)

    # ---- 画面の組み立て ----
    def build(self):
        def bar(parent, **k):
            f = ttk.Frame(parent)
            f.pack(fill="x", pady=3, **k)
            return f
        def button(parent, text, cmd, icon=None, variant="normal", padx=8, pady=3, **k):
            k.pop("width", None)
            b = HaloButton(parent, text=text, command=cmd, icon=icon, variant=variant, padx=padx, pady=pady, **k)
            b.pack(side="left", padx=2)
            return b
        def _top_actions(rbar):
            button(rbar, "戻す", lambda: self.history(False), icon="undo")
            button(rbar, "やり直す", lambda: self.history(True), icon="redo")
            button(rbar, "別案を保存", self.save, icon="save")
            button(rbar, "設計へ反映", self.reflect, icon="check", variant="crystal")
        T.header(self, "MOTION  3D", right_builder=_top_actions, compact=True).pack(fill="x")
        T.status_bar(self, textvariable=self.message, padx=12, pady=5)[0].pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(side="bottom", fill="x")
        self.progress.start()
        head = bar(self, padx=8)
        ttk.Label(head, text="◆ 役", foreground=T.CRYSTAL).pack(side="left", padx=4)
        self.role = ttk.Combobox(head, state="readonly", width=10)
        self.role.pack(side="left")
        self.role.bind("<<ComboboxSelected>>", lambda e: self.choose_role())
        ttk.Label(head, text="  視点", foreground=T.INK_DIM).pack(side="left", padx=(6, 4))
        seg_v = HaloSegment(head)
        seg_v.pack(side="left")
        for name, yaw in VIEWS:
            seg_v.add(name, lambda n=name, y=yaw: self.look(n, y), padx=7, pady=2)
        button(head, "手へ寄る", lambda: self.live and self.close_up(), icon="focus")
        button(head, "無地 C", self.toggle_clay, icon="clay")
        button(head, "元の骨 B", self.toggle_ghost, icon="bone")
        side_outer = tk.Frame(self, bg=T.BG, padx=8, pady=4, width=342)
        side_outer.pack(side="right", fill="y")
        sec_p = HaloSection(side_outer, "部位・編集モード", tag="RIG", pady=(0, 5), pad=(7, 4))
        side = sec_p.body
        grid = tk.Frame(side, bg=T.SURFACE)
        grid.pack(fill="x")
        self.part_buttons = {}
        for i, (k, name) in enumerate(PARTS):
            b = HaloButton(grid, text=f"{i+1} {name}", variant="normal", chamfer=3,
                           padx=5, pady=2, font_size=8, parent_bg=T.SURFACE,
                           command=lambda k=k: self.select(k))
            b.grid(row=i//3, column=i % 3, padx=1, pady=1, sticky="ew")
            grid.columnconfigure(i % 3, weight=1)
            self.part_buttons[k] = b
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=2)
        self.method = tk.StringVar(self, value="goal")
        for text, k in (("目標から解く", "goal"), ("関節を回す", "joint"), ("指", "finger")):
            ttk.Radiobutton(row, text=text, variable=self.method, value=k, command=self.change_method).pack(side="left", padx=2)
        self.joint = ttk.Combobox(row, state="readonly", width=9, values=[v for k, v in JOINTS.items()])
        self.joint.pack(side="left")
        self.joint.bind("<<ComboboxSelected>>", lambda e: self.pick_joint())
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=1)
        self.finger_buttons = {}
        for k, name in fingers.PARTS.items():
            if name.startswith("右") and k == "Thumb.R":
                tk.Label(row, text="右", bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="left")
            if k == "Thumb.L":
                tk.Label(row, text=" 左", bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="left")
            b = HaloButton(row, text=name[1], variant="normal", chamfer=2, padx=4, pady=1,
                           font_size=8, parent_bg=T.SURFACE, command=lambda k=k: self.select(k, "finger"))
            b.pack(side="left", padx=1)
            self.finger_buttons[k] = b
        self.names, self.entries = [], {}
        def entry(parent, key, width=8):
            v = tk.StringVar(self)
            e = ttk.Entry(parent, textvariable=v, width=width, justify="right")
            e.pack(side="left", padx=2)
            e.bind("<Return>", lambda _: self.numbers())
            self.entries[key] = v
            return e
        for title, keys in (("目標 m   左右・前後・高さ", ("x", "y", "z")), ("向き °   前・左・上の軸", ("tx", "ty", "tz")),
                            ("効く区間   始・終", ("h0", "h1")), ("つなぎを含む区間   始・終", ("r0", "r1"))):
            v = tk.StringVar(self, value=title)
            self.names.append(v)
            tk.Label(side, textvariable=v, bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8), anchor="w").pack(anchor="w")
            row = tk.Frame(side, bg=T.SURFACE)
            row.pack(fill="x", pady=0)
            for k in keys:
                entry(row, k)
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=1)
        self.swivel_name = tk.StringVar(self, value="ひじ・ひざの向き °")
        tk.Label(row, textvariable=self.swivel_name, bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="left")
        entry(row, "swivel", 6)
        tk.Label(row, text="  頭の割合", bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="left")
        entry(row, "head", 5)
        self.flags = {}
        for k, text in (("stay", "目標点に留める（外すとずれを足す）"), ("chest", "胸から見た位置で保つ（手）"),
                        ("lean", "届かない分は上体を倒す（手）"), ("wrist", "手の向きを世界で保つ（手）")):
            v = self.flags[k] = tk.BooleanVar(self)
            ttk.Checkbutton(side, text=text, variable=v, command=self.numbers).pack(anchor="w")
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=1)
        tk.Label(row, text="固定", bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(8)).pack(side="left")
        for k, name in TIPS.items():
            v = self.flags[k] = tk.BooleanVar(self)
            ttk.Checkbutton(row, text=name, variable=v, command=self.numbers).pack(side="left", padx=2)
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=(3, 0))
        button(row, "数値を適用 Enter", self.numbers, icon="check", variant="crystal", pady=2)
        button(row, "やめる Esc", self.cancel, icon="undo", pady=2)

        sec_l = HaloSection(side_outer, "編集の一覧", tag="EDITS", expand=True, pady=(0, 0), pad=(7, 4))
        side2 = sec_l.body
        self.list = T.styled_listbox(side2, height=3)
        self.list.pack(fill="both", expand=True)
        self.list.bind("<<ListboxSelect>>", self.from_list)
        self.every = tk.BooleanVar(self, value=True)
        self.every_box = ttk.Checkbutton(side2, text="踊りのくり返しの、全部の周へ同じ編集を入れる", variable=self.every)
        row = tk.Frame(side2, bg=T.SURFACE)
        row.pack(fill="x", pady=2)
        button(row, "削除", self.remove, icon="remove", padx=6, pady=2)
        self.check_button = button(row, "確定して検査", self.verify, icon="check", variant="primary", padx=8, pady=2)
        self.output = tk.BooleanVar(self, value=True)
        ttk.Checkbutton(row, text="GLB照合", variable=self.output).pack(side="left", padx=4)
        self.report = T.styled_text(side2, height=3, width=40, wrap="word", state="disabled")
        self.report.pack(fill="x", pady=(2, 0))
        foot = bar(self, side="bottom", padx=8)
        self.legend = tk.StringVar(self, value="時間軸   蒼 支持足（上 左・下 右）   金 握り   赤 保護コマ   金帯 編集区間（白い線をドラッグ）")
        ttk.Label(self, textvariable=self.legend, padding=(10, 0), style="Dim.TLabel").pack(side="bottom", fill="x")
        self.play_button = button(foot, "再生  Space", self.play, icon="play", variant="crystal")
        button(foot, "◀", lambda: self.seek(self.f-1), icon="prev", padx=6, pady=3)
        button(foot, "▶", lambda: self.seek(self.f+1), icon="next", padx=6, pady=3)
        self.beat_text = tk.StringVar(self)
        self.where = tk.StringVar(self)
        ttk.Label(foot, textvariable=self.where, width=24).pack(side="left", padx=6)
        ttk.Label(foot, textvariable=self.beat_text).pack(side="left")
        self.hint = tk.StringVar(self, value=mac_tk.words(self, "左ドラッグ 印を動かす   右ドラッグ 回す   中ドラッグ ずらす   ホイール 寄る"))
        ttk.Label(self, textvariable=self.hint, padding=(10, 0), style="Dim.TLabel").pack(side="bottom", fill="x")      # 再生の行に並べると、幅が足りず切れる
        self.track = tk.Canvas(self, height=74, bg=T.VOID, highlightthickness=1, highlightbackground=T.BORDER)
        self.track.pack(side="bottom", fill="x", padx=8, pady=2)
        self.track.bind("<Configure>", lambda e: self.timeline())
        self.track.bind("<Button-1>", self.track_down)
        self.track.bind("<B1-Motion>", self.track_move)
        self.track.bind("<ButtonRelease-1>", self.track_up)
        vp = ViewportFrame(self, bg=T.VOID)
        vp.pack(fill="both", expand=True, padx=(8, 0), pady=2)
        self.canvas = tk.Canvas(vp.inner, bg=T.VOID, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8)
        self.screen = Screen(self.canvas)
        self.canvas.bind("<Configure>", lambda e: self.request())
        self.canvas.bind("<Button-1>", self.down)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.up)
        mac_tk.camera(self.canvas, lambda e: setattr(self, "orbiting", (e.x, e.y, e.num)), self.orbit)
        mac_tk.wheel(self.canvas, self.zoom)
        self.bind("<KeyPress>", self.key)
        self.orbiting = None

    def wait(self):
        """計算は別スレッド。描画の準備と操作は、窓のスレッドだけで行う"""
        if self.thread.is_alive():
            self.message.set(f"{self.box.get('note', '準備中')}   •   {perf_counter()-self.began:.0f} 秒。陰影の部品が新しいときは10分以上かかることがあります")
            self.after(200, self.wait)
            return
        self.progress.stop()
        self.progress.pack_forget()
        if "error" in self.box:
            self.message.set("開けませんでした   "+str(self.box["error"]))
            return
        self.live = v = self.box["live"]
        try:
            v.prepare()
        except Exception as err:
            self.live = None
            self.message.set("描画の準備に失敗しました   "+str(err))
            return
        self.role.configure(values=list(v.base))
        self.role.set(v.main)
        if v.marks:                     # 踊り。時間軸の下に拍の段を足す
            self.track.configure(height=74+BEATS)
            self.title("3D 編集   •   踊り   •   Motion Studio")
            self.legend.set("時間軸   青 支持足   緑 編集の区間（白い線をドラッグ）   いちばん下 ◇決め ○拍（押すと、その拍の編集を始めます。[ と ] で前後の拍へ）")
            self.hint.set(mac_tk.words(self, "左ドラッグ 印を動かす   右 回す   中ドラッグ ずらす   ホイール 寄る"))
            if any(q["motion"].get("loop") for _, q, _, _ in dance.shots(v.config["movie"])):
                self.every_box.pack(anchor="w", before=self.list, pady=(4, 0))
        hidden = v.lite.hidden if v.lite else 0
        self.message.set(f"準備 {v.stats['prepare_s']+v.stats['first_draw_s']:.0f} 秒。印をつかんで動かすと、その場で姿勢が変わります"
                         + (f"　骨の上限のため {hidden} 人は簡易表示に出ません" if hidden else ""))
        self.seek(min(self.start, v.base[v.main].F-1))
        self.refresh()
        self.canvas.focus_set()

    # ---- 状態 ----
    @property
    def plan(self):
        return self.live.now[self.live.main]

    def part(self):
        return self.trial["part"] if self.trial else None

    def refresh(self):
        """一覧・数値・時間軸を今の状態に合わせる"""
        v = self.live
        self.list.delete(0, "end")
        for e, info in zip(v.edits, v.info):
            who = "" if e["role"] in (None, v.main) else e["role"]+" "
            m = self.mark_at(e["frame"], e["role"] or v.main)
            self.list.insert("end", f" {e['id']}   {who}{LABEL[e['part']]}{'（関節）' if e['method'] == 'joint' else '（指）' if e['method'] == 'finger' else ''}   "
                             f"{e['range'][0]}〜{e['range'][1]}{f'   {self.beat_name(m)}' if m else ''}   {self.amount(e, info)}")
        if self.trial:
            for i, e in enumerate(v.edits):
                if e["id"] == self.trial.get("id"):
                    self.list.selection_set(i)
        self.fill()
        self.timeline()
        self.request()

    def fill(self):
        e = self.trial
        for k, b in self.part_buttons.items():
            on = e and e["part"] == k and e["method"] == "goal"
            b.configure(bg=T.HALO if on else T.RAISED, fg=T.INK_ON_HALO if on else T.INK)
        for k, b in self.finger_buttons.items():
            on = e and e["part"] == k
            b.configure(bg=T.HALO if on else T.RAISED, fg=T.INK_ON_HALO if on else T.INK)
        finger = bool(e) and e["method"] == "finger"
        self.names[1].set("曲げを足す °   根元・第2関節・第1関節" if finger else "向き °   前・左・上の軸")
        self.swivel_name.set("となりから開く °" if finger else "ひじ・ひざの向き °")
        for v in self.entries.values():
            v.set("")
        for v in self.flags.values():
            v.set(False)
        if not e:
            return
        def text(x):
            return f"{x:.4f}".rstrip("0").rstrip(".")
        self.method.set(e["method"])
        self.joint.set(JOINTS.get(e["part"], ""))
        self.names[0].set("目標 m   胸から 前・左・上" if e.get("space") == "chest" else "目標 m   左右・前後・高さ")
        if e.get("goal"):
            for k, x in zip("xyz", e["goal"]):
                self.entries[k].set(text(x))
        for k, x in zip(("tx", "ty", "tz"), e.get("bend") or e.get("turn") or ()):
            self.entries[k].set(text(x))
        if finger:
            self.entries["swivel"].set(text(e["spread"]))
        for k, x in zip(("h0", "h1", "r0", "r1"), (*e["hold"], *e["range"])):
            self.entries[k].set(str(x))
        for k in ("swivel", "head"):
            if e.get(k) is not None:
                self.entries[k].set(text(e[k]))
        self.flags["stay"].set(e.get("follow") == "stay")
        self.flags["chest"].set(e.get("space") == "chest")
        self.flags["lean"].set(bool(e.get("lean")))
        self.flags["wrist"].set(e.get("wrist") == "keep")
        for k in TIPS:
            self.flags[k].set(k in e.get("keep", []))

    @staticmethod
    def amount(e, info):
        """腕・足・腰は動いた量、視線と関節は回った量、指は直した後の曲げ"""
        if e["method"] == "finger":
            return "曲げ "+"・".join(f"{x:.0f}" for x in info["bend_deg"])+f" 度　開き {info['spread_deg']:.0f} 度"
        return f"最大 {info['peak_deg']:.0f} 度" if e["method"] == "joint" or e["part"] == "gaze" else f"最大 {info['peak_mm']:.0f} mm"

    def note(self, lines):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", "\n".join(lines))
        self.report.configure(state="disabled")

    # ---- 選ぶ ----
    def default(self, part, method="goal"):
        """いまのコマを中心に、カット内へ収めた新しい編集"""
        v = self.live
        r = v.core.roles[v.active]
        a, n = r.cut(self.f)
        last, w = a+n-1, max(direct.RAMP+1, round(.35*v.core.fps))
        def side(edge, far):
            # カットの端が近ければ、端まで効かせる。
            return (edge, edge) if abs(self.f-edge) <= direct.RAMP else (self.f, far)
        h0, r0 = side(a, max(a, self.f-w))
        h1, r1 = side(last, min(last, self.f+w))
        e = dict(part=part, method=method, frame=self.f, range=[r0, r1], hold=[h0, h1])
        mark = self.mark_at(self.f)
        if mark:                        # 拍の印の上では、前後の拍までをつなぎにする
            e.update(dance.slot(v.config["movie"], mark, part))
        if v.active != v.main:
            e["role"] = v.active
        if method == "joint":
            e["turn"] = [0., 0., 0.]
        elif method == "finger":
            e.update(bend=[0., 0., 0.], spread=0.)
        else:
            e["goal"] = self.live.tip(part, self.f).round(5).tolist()
            if part == "gaze":
                q = v.now[v.active]
                e["goal"] = (v.s.point(q, self.f, "head_center")+q.root[self.f, :3, 0]/v.s.scale*1.2).round(5).tolist()
            if part == "Pelvis":
                e["keep"] = ["Foot.L", "Foot.R"]
            if mark and part.startswith("Hand"):        # 決めの手は胸から見た位置で持つ。体が揺れても形が崩れない
                e.update(space="chest", follow="stay", goal=self.convert(e["goal"], "chest", self.f))
        return e

    # ---- 踊りの拍 ----
    def mark_at(self, f, role=None):
        """f コマ目の拍の印。踊っているのは主役だけ"""
        v = self.live
        if (role or v.active) != v.main:
            return None
        return next((m for m in v.marks if m["frame"] == f), None)

    @staticmethod
    def beat_name(m):
        return f"{m['cycle']}周 {m['beat']:g}拍目"+(f" 決め {m['pose']}" if m["pose"] else "")

    def pick_mark(self, m):
        """拍の印を選ぶ。そのコマへ移り、選んでいた部位（無ければ右手）の、その拍の編集を始める"""
        v = self.live
        if v.active != v.main:
            self.role.set(v.main)
            self.choose_role()
        part, method = (self.trial["part"], self.trial["method"]) if self.trial else ("Hand.R", "goal")
        self.seek(m["frame"])
        self.select(part, method)
        self.message.set(f"{self.beat_name(m)} を選びました。{LABEL[part]}の印を動かすと、この拍の編集になります"
                         + ("（全部の周へ入ります）" if self.spread() else ""))

    def next_mark(self, step):
        """前後の拍へ移る"""
        near = [m for m in self.live.marks if (m["frame"]-self.f)*step > 0]
        if near:
            self.pick_mark(near[0 if step > 0 else -1])

    def spread(self):
        """この編集を、くり返しの全部の周へ配るか"""
        return bool(self.live.marks) and self.every.get() and self.live.active == self.live.main

    def select(self, part, method="goal"):
        if not self.live:
            return
        self.stop()
        self.fail = None
        for e in reversed(self.live.edits):
            if (e["part"], e["method"], e["role"] or self.live.main) == (part, method, self.live.active) and e["hold"][0] <= self.f <= e["hold"][1]:
                self.trial, self.auto = deepcopy(e), False
                break
        else:
            self.trial, self.auto = self.default(part, method), True
        self.fill()
        self.timeline()
        self.request()

    def change_method(self):
        if not self.live:
            return
        if self.method.get() == "finger":
            p = self.part() or ""
            self.select(p if p in fingers.PARTS else "Index"+(p[-2:] if p[-2:] in (".L", ".R") else ".R"), "finger")
        elif self.method.get() == "joint":
            p = self.part()
            self.select({"gaze": "Head"}.get(p, "Hand"+p[-2:] if p in fingers.PARTS else p or "Forearm.R"), "joint")
        else:
            p = self.part()
            side = (p or "Hand.R")[-2:]
            self.select(p if p in direct.GOALS else "gaze" if p in ("Head", "Neck") else
                        ("Foot" if p and p.startswith(("Upper", "Lower", "Toes")) and "Arm" not in p and "Chest" not in p else "Hand")+(side if side in (".L", ".R") else ".R"))

    def pick_joint(self):
        name = next(k for k, v in JOINTS.items() if v == self.joint.get())
        self.select(name, "joint")

    def from_list(self, event):
        pick = self.list.curselection()
        if pick and self.live:
            e = self.live.edits[pick[0]]
            role = e["role"] or self.live.main
            if role != self.live.active:
                self.role.set(role)
                self.choose_role()
            self.trial, self.fail, self.auto = deepcopy(e), None, False
            self.seek(e["frame"])
            self.fill()

    def choose_role(self):
        self.live.active = self.role.get()
        self.trial = self.fail = None
        self.refresh()

    def close_up(self):
        """選んでいる手へ寄る。指は全身の絵では見えない"""
        v = self.live
        part = (self.trial or {}).get("part", "Hand.R")
        hand = "Hand"+(part[-2:] if part[-2:] in (".L", ".R") else ".R")
        if self.camera_mode == "本番":
            self.look("斜め", 45)
        self.camera_mode = "自由"
        self.near = True
        q, i, j = v.now[v.active], v.s.rig.i[hand], v.s.rig.i["Middle1"+hand[-2:]]
        self.view.update(distance=.62/v.s.scale, target=v.core.roles[v.active].world([self.f], (q.P[i]*.3+q.P[j]*.7)[[self.f]])[0].tolist())
        self.request()

    def look(self, name, yaw):
        self.camera_mode = name
        if self.near:                           # 手への寄りから戻る
            self.near = False
            self.view.pop("target", None)
            self.view["distance"] = 3.4
        if yaw is not None:
            q = self.live.now[self.live.active] if self.live else None
            # 正面は、人物が向いている方向から見る。
            self.view["yaw"] = yaw+(float(q.A["facing"][self.f]) if q is not None else 0.)
            self.view["pitch"] = 8
        self.request()

    # ---- 編集 ----
    def apply(self):
        """今の試しを記録へ入れる。両立しなければ、記録も姿勢も元のまま"""
        t = perf_counter()
        try:
            self.widen()
        except (Refused, ValueError) as err:
            self.fail = err
            where = getattr(err, "where", {})
            self.message.set("適用していません   "+str(err)+("   →  "+where["hint"] if where.get("hint") else ""))
            self.note(["適用していません。記録と姿勢は元のままです", str(err), where.get("hint", ""),
                       f"frame で届く位置   {where['nearest_m']}" if "nearest_m" in where else ""])
            self.request()
            return False
        self.fail = None
        name = self.trial.get("id")
        if self.spread():               # 配った後は、いま直しているコマの周を選んだままにする
            name = next((x["id"] for x in self.live.edits if x["frame"] == self.trial["frame"] and x["part"] == self.trial["part"]
                         and (name is None or dance.family(x["id"]) == dance.family(name))), name)
        e = next(x for x in self.live.edits if x["id"] == (name or self.live.edits[-1]["id"]))
        info = self.live.info[self.live.edits.index(e)]
        self.trial = deepcopy(e)
        self.stats["apply_ms"] = (perf_counter()-t)*1000
        self.message.set(f"適用しました   {e['id']}   {info['frames'][0]}〜{info['frames'][1]} コマ   {self.amount(e, info)}   "
                         f"つなぎの速さ {info['blend_speed_m_s']:.2f} m/秒   区間の外は変えていません")
        self.note(["仮の状態です。揺れと布、表面、接地は「確定して検査」で計算します"])
        self.refresh()
        return True

    def widen(self):
        """適用する。区間をまだ決めていない新しい編集だけは、つなぎが急なら前後へ少しずつ広げて試す"""
        e, v = self.trial, self.live
        a, n = v.core.role(e).cut(e["frame"])
        while True:
            try:
                return v.put(e, self.spread())
            except Refused as err:
                r0, r1 = e["range"]
                wide = [max(a, r0-2), min(a+n-1, r1+2)]
                if not (self.auto and err.where.get("steep")) or wide == [r0, r1] or r1-r0 > 2*v.core.fps:
                    raise
                e["range"] = wide

    def numbers(self):
        """数値欄と選択から、今の試しを作り直して適用する"""
        if not self.trial:
            self.message.set("先に部位を選んでください")
            return
        e = {k: v for k, v in self.trial.items() if k not in ("turn", "swivel", "head", "lean", "wrist", "basis")}
        try:
            def many(keys, kind):
                raw = [self.entries[k].get().strip() for k in keys]
                return [kind(x) for x in raw] if all(raw) else None
            goal, turn = many("xyz", float), many(("tx", "ty", "tz"), float)
            old = e["hold"], e["range"]
            e["hold"], e["range"] = many(("h0", "h1"), int), many(("r0", "r1"), int)
            self.auto = self.auto and old == (e["hold"], e["range"])
            if e["hold"] is None or e["range"] is None:
                raise ValueError("区間を入れてください")
            e["frame"] = min(max(e["frame"], e["hold"][0]), e["hold"][1])
            swivel, share = (self.entries[k].get().strip() for k in ("swivel", "head"))
        except ValueError as err:
            self.message.set("数値を確認してください   "+str(err))
            return
        hand = e["part"].startswith("Hand") and e["method"] == "goal"
        if e["method"] == "finger":
            try:
                e.update(bend=turn or [0., 0., 0.], spread=float(swivel or 0))
            except ValueError as err:
                self.message.set("数値を確認してください   "+str(err))
                return
            self.trial = e
            self.apply()
            return
        if e["method"] == "goal":
            space = "chest" if hand and self.flags["chest"].get() else "world"
            if goal:
                if space != e.get("space", "world"):
                    goal = self.convert(goal, space)
                e["goal"] = goal
            e["space"] = space
            if turn and any(turn):
                e["turn"] = turn
            e["follow"] = "stay" if self.flags["stay"].get() or e["part"] == "gaze" else "shift"
            if swivel and e["part"] in TIPS:
                e["swivel"] = float(swivel)
            if share and e["part"] == "gaze":
                e["head"] = float(share)
            if hand:
                e["wrist"] = "keep" if self.flags["wrist"].get() else "follow"
                if self.flags["lean"].get():
                    e["lean"] = True
        else:
            e["turn"] = turn or [0., 0., 0.]
        e["keep"] = [k for k in TIPS if self.flags[k].get() and k != e["part"]]
        self.trial = e
        self.apply()

    def convert(self, goal, space, f=None):
        """世界の点 ⇔ 胸から見た点"""
        v = self.live
        r, f = v.core.roles[v.active], self.trial["frame"] if f is None else f
        q, i, s = v.now[v.active], v.s.rig.i["UpperChest"], v.s.scale
        if space == "chest":
            x = r.skel([f], np.asarray([goal]))[0]
            return (q.D[i, f].T@(x-q.P[i, f])*s).round(5).tolist()
        return r.world([f], (q.P[i, f]+q.D[i, f]@(np.asarray(goal)/s))[None])[0].round(5).tolist()

    def cancel(self):
        self.trial = self.fail = self.drag = None
        if self.live:
            self.message.set("試しを取り消しました。記録は変わっていません")
            self.refresh()

    def remove(self):
        pick = self.list.curselection()
        if pick and self.live:
            try:
                name = self.live.edits[pick[0]]["id"]
                if self.spread():
                    self.live.set([e for e in self.live.edits if dance.family(e["id"]) != dance.family(name)])
                else:
                    self.live.drop(name)
            except Refused as err:
                self.message.set("外せません。後の編集が両立しなくなります   "+str(err))
                return
            self.trial = self.fail = None
            self.refresh()

    def history(self, redo):
        if self.live and not self.drag:
            self.stop()
            if self.live.undo(redo):
                self.trial = self.fail = None
                self.message.set(("やり直しました" if redo else "取り消しました")+f"   編集 {len(self.live.edits)} 件")
                self.note([])
                self.refresh()

    # ---- 3D の操作 ----
    def size(self):
        return max(64, self.canvas.winfo_width()//4*4), max(64, self.canvas.winfo_height())

    def eye(self):
        return None if self.camera_mode == "本番" else self.view

    def anchor(self):
        """つかむ点。目標、または関節の位置"""
        e, v = self.trial, self.live
        if e["method"] == "finger":
            return v.core.roles[v.active].world([self.f], fingers.tips(v.s.rig, v.shown[0][:, None], v.shown[1][:, None], e["part"]))[0]
        if e["method"] == "joint":
            i = v.s.rig.i[e["part"]]
            return v.core.roles[v.active].world([self.f], v.shown[1][i][None])[0]
        if e.get("space") == "chest":
            return np.asarray(self.convert(e["goal"], "world"))
        return np.asarray(e["goal"], float)

    def handles(self):
        """つまむ所。中央と3本の軸"""
        at = self.anchor()
        size, eye = self.size(), self.eye()
        depth = self.live.screen(at, self.f, size, eye)[0, 2]
        pts = self.live.screen(np.vstack([at, at+np.eye(3)*depth*.11]), self.f, size, eye)
        return pts[:, :2]

    def down(self, e):
        self.canvas.focus_set()
        if not self.live:
            return
        self.stop()
        xy = np.array([e.x, e.y], float)
        if self.trial and self.trial["frame"] == self.f:
            h = self.handles()
            d = np.linalg.norm(h-xy, axis=1)
            i = int(d.argmin())
            if d[i] < PICK:
                self.drag = dict(start=xy, axis=None if i == 0 else i-1, at=self.anchor(), turn=list(self.trial.get("bend") or self.trial.get("turn") or [0, 0, 0]), spread=self.trial.get("spread", 0.))
                self.fail = None
                return
        marks = self.marks()
        k = min(marks, key=lambda k: np.linalg.norm(marks[k]-xy))
        if np.linalg.norm(marks[k]-xy) < PICK*1.4:
            self.select(k, "finger" if k in fingers.PARTS else "joint" if self.method.get() == "joint" and k in JOINTS else "goal")
            if self.trial["frame"] != self.f:
                self.seek(self.trial["frame"])
            self.drag = dict(start=xy, axis=None, at=self.anchor(), turn=list(self.trial.get("bend") or self.trial.get("turn") or [0, 0, 0]), spread=self.trial.get("spread", 0.))

    def motion(self, e):
        if not self.drag:
            return
        self.drag["event"] = perf_counter()
        g, t = self.drag, self.trial
        end = np.array([e.x, e.y], float)
        if t["method"] == "finger":
            # 下へ引くと、根元から先までそろって曲がる。横へ引くと開く。どちらか大きい方だけに効かせる
            d = end-g["start"]
            if abs(d[1]) >= abs(d[0]):
                t["bend"] = [round(float(np.clip(x+d[1]*.6*r, -150, 150)), 1) for x, r in zip(g["turn"], (1., 1.1, .7))]
            else:
                t["bend"], t["spread"] = list(g["turn"]), round(float(np.clip(g["spread"]+d[0]*.25, -60, 60)), 1)
        elif t["method"] == "joint":
            # 横の動きで回す。中央をつかんだときは上の軸。
            axis = 2 if g["axis"] is None else (1, 0, 2)[g["axis"]]
            t["turn"] = list(g["turn"])
            t["turn"][axis] = round(float(np.clip(g["turn"][axis]+(end-g["start"])[0]*.4, -180, 180)), 2)
        else:
            at = self.live.move(g["at"], g["start"], end, self.f, self.size(), self.eye(), g["axis"])
            t["goal"] = self.convert(at, "chest") if t.get("space") == "chest" else at.round(5).tolist()
        g["moved"] = True
        self.request()                  # 欄の数値は離した時に書き直す。毎回書くと表示が遅れる

    def up(self, e):
        g, self.drag = self.drag, None
        if g and g.get("moved"):
            self.apply()

    def orbit(self, e):
        if not self.live or self.drag:
            return
        x, y, button = self.orbiting or (e.x, e.y, 3)
        dx, dy = e.x-x, e.y-y
        self.orbiting = e.x, e.y, button
        self.camera_mode = "自由"
        if button == 3:
            self.view["yaw"] -= dx*.4
            self.view["pitch"] = float(np.clip(self.view["pitch"]+dy*.3, -40, 85))
        else:
            v, size = self.live, self.size()
            at = np.asarray(self.view.get("target") if self.view.get("target") is not None else v.now[v.active].A["body"][self.f], float)
            self.view["target"] = v.move(at, (0, 0), (-dx, -dy), self.f, size, self.view).tolist()
        self.request()

    def zoom(self, e):
        if self.camera_mode == "本番":
            self.camera_mode = "自由"
        self.view["distance"] = float(np.clip(self.view["distance"]*.88**(e.delta/120), .5, 30))
        self.request()

    def marks(self):
        v = self.live
        r = v.core.roles[v.active]
        if self.method.get() == "finger":
            D, P = v.shown[0][:, None], v.shown[1][:, None]
            names = [k for k in fingers.PARTS if all(b in v.s.rig.i for b in fingers.bones(k))]
            pts = v.screen(r.world([self.f]*len(names), np.concatenate([fingers.tips(v.s.rig, D, P, k) for k in names])), self.f, self.size(), self.eye())[:, :2]
            return dict(zip(names, pts))
        names = list(JOINTS) if self.method.get() == "joint" else [*TIPS, "Pelvis", "Head"]
        ids = [v.s.rig.i[n] for n in names if n in v.s.rig.i]
        P = v.shown[1][ids]
        pts = v.screen(r.world([self.f]*len(ids), P), self.f, self.size(), self.eye())[:, :2]
        return {("gaze" if n == "Head" and self.method.get() == "goal" else n): p for n, p in zip(names, pts)}

    # ---- 描画 ----
    def request(self):
        if self.live and self.pending is None and not self.playing:
            self.pending = self.after_idle(self.render)

    def render(self):
        self.pending = None
        if not self.live:
            return
        from ..core import strokes
        v, size = self.live, self.size()
        # 操作中と、適用できなかった試しだけを1コマ解く。それ以外は記録した姿勢を出す。
        trial = self.trial if self.trial and (self.drag or self.fail) else None
        try:
            draw = v.frame if self.playing else v.draw
            img = draw(self.f, size, self.eye(), "clay" if self.clay else None, *([] if self.playing else [trial]))
        except (Refused, ValueError) as err:
            self.message.set("この区間では解けません   "+str(err))
            self.fail, trial = err, None
            img = v.draw(self.f, size, self.eye(), "clay" if self.clay else None)
        img = np.ascontiguousarray(img)
        if not self.playing:
            self.overlay(strokes.pen(), img, v, size, trial)
        self.screen.show(img)
        self.stats["shown"] += 1
        if self.drag and "event" in self.drag:
            self.stats["lag"].append((perf_counter()-self.drag.pop("event"))*1000)
        if trial is not None and self.drag and trial["method"] == "finger":
            self.say(f"{LABEL[trial['part']]}   曲げ {trial['bend'][0]:+.0f}・{trial['bend'][1]:+.0f}・{trial['bend'][2]:+.0f} 度   開き {trial['spread']:+.0f} 度   （上下に引くと曲げ、左右に引くと開き）")
        elif trial is not None and self.drag:
            short = v.shortfall
            self.say(f"{LABEL[trial['part']]}   目標に {direct.m_to_mm(short*(1 if trial['part'] == 'gaze' else v.s.scale)):.0f} mm 届いていません" if short > 1e-4 and trial["part"] != "gaze"
                             else f"目と頭で {short:.0f} 度足りません" if short > .5 else "操作中（この1コマだけを計算）。離すと区間全体へ適用します")
        self.say(f"出力 {self.f}   {self.f/self.plan.fps:.3f} 秒   "+("確定" if v.settled else "仮")+("・検査済" if v.checked else ""), self.where)
        if v.marks:
            m = self.mark_at(self.f)
            self.say("   "+self.beat_name(m) if m else "", self.beat_text)

    def say(self, text, var=None):
        """同じ文なら書き直さない（Tk の組み直しを避ける）"""
        var = var or self.message
        if getattr(var, "last", None) != text or var.get() != text:
            var.last = text
            var.set(text)

    def overlay(self, cv2, img, v, size, trial):
        r, rig, eye = v.core.roles[v.active], v.s.rig, self.eye()
        def bones(P, color, width):
            for chain in CHAINS:
                ids = [rig.i[k] for k in chain if k in rig.i]
                pts = v.screen(r.world([self.f]*len(ids), P[ids]), self.f, size, eye)
                if (pts[:, 2] > .05).all() and np.abs(pts[:, :2]).max() < 1e5:
                    cv2.polylines(img, [np.round(pts[:, :2]*8).astype(np.int32)], False, color, width, cv2.LINE_AA, 3)
        base = v.base[v.active]
        if self.ghost and not np.array_equal(v.shown[1], base.P[:, self.f]):
            bones(base.P[:, self.f], OLD, 2)
            bones(v.shown[1], NOW, 1)
        for k, p in self.marks().items():
            if np.abs(p).max() < 1e5:
                on = self.trial and self.trial["part"] == k
                c = tuple(int(x) for x in p)
                cv2.circle(img, c, 7 if on else 5, (20, 36, 56), -1, cv2.LINE_AA)
                cv2.circle(img, c, 6 if on else 4, SELECT if on else NOW, 2, cv2.LINE_AA)
        if self.trial and self.trial["frame"] == self.f:
            h = self.handles()
            if self.trial["method"] == "finger":
                if np.abs(h).max() < 1e5:
                    cv2.circle(img, tuple(int(x) for x in h[0]), 9, BAD if self.fail else SELECT, 2, cv2.LINE_AA)
            elif np.abs(h).max() < 1e5:
                o = tuple(int(x) for x in h[0])
                for (color, _), p in zip(AXES, h[1:]):
                    cv2.arrowedLine(img, o, tuple(int(x) for x in p), (20, 36, 56), 5, cv2.LINE_AA, tipLength=.2)
                    cv2.arrowedLine(img, o, tuple(int(x) for x in p), color, 3, cv2.LINE_AA, tipLength=.2)
                cv2.circle(img, o, 10, BAD if self.fail or v.shortfall > 1e-4 else SELECT, 2, cv2.LINE_AA)

    # ---- 時間 ----
    def seek(self, f):
        if not self.live:
            return
        self.f = int(np.clip(f, 0, self.plan.F-1))
        self.timeline()
        self.request()

    def play(self):
        """等速。遅れたら、今の時刻のコマまで飛ばす"""
        if self.playing:
            self.stop()
            return
        if not self.live:
            return
        self.message.set("揺れと布を計算しています")
        self.update_idletasks()
        self.live.settle()
        self.trial = self.fail = None
        q = self.plan
        first = 0 if self.f >= q.F-1 else self.f
        self.play_button.configure(text="停止  Space")
        self.playing = "start"
        todo, began = list(range(first, q.F)), perf_counter()
        def prepare():
            """先に絵を用意する。前に描いたコマは、姿勢が変わっていなければそのまま使う"""
            t = perf_counter()
            while todo and perf_counter()-t < .05:
                self.live.frame(todo.pop(0), self.size(), self.eye(), "clay" if self.clay else None)
            self.say(f"再生の準備   {q.F-first-len(todo)} / {q.F-first} コマ")
            if todo:
                self.playing = self.after(1, prepare)
            else:
                self.stats["play_prepare_s"] = perf_counter()-began
                self.roll(first)
        prepare()

    def roll(self, first):
        """等速で出す"""
        clock = dict(t=perf_counter(), first=first, last=None, skipped=0, shown=0)
        self.message.set("等速で再生中")
        def tick():
            q = self.plan
            f = first+int((perf_counter()-clock["t"])*q.fps)
            if f >= q.F:
                clock["skipped"] += max(0, q.F-1-clock["last"])
                self.f = q.F-1
                self.stats.update(skipped=clock["skipped"], play_frames=q.F-first)
                self.stop()
                self.message.set(f"再生 {q.F-first} コマ   飛ばしたコマ {clock['skipped']}")
                return
            if f != clock["last"]:
                if clock["last"] is not None:
                    clock["skipped"] += f-clock["last"]-1
                else:
                    clock["skipped"] += f-first
                clock["last"] = self.f = f
                self.render()
                self.cursor()
            wait = clock["t"]+(f-first+1)/q.fps-perf_counter()
            self.playing = self.after(max(1, int(wait*1000)), tick)
        tick()

    def stop(self):
        if self.playing:
            if self.playing != "start":
                self.after_cancel(self.playing)
            self.playing = None
            self.play_button.configure(text="再生  Space")
            self.timeline()
            self.request()

    def scale(self):
        return max(1, self.track.winfo_width()-28)/max(1, self.plan.F-1)

    def timeline(self):
        if not self.live:
            return
        c, v = self.track, self.live
        c.delete("all")
        r, k = v.core.roles[v.active], self.scale()
        def box(a, b, y, h, color, **o):
            c.create_rectangle(14+(a-.5)*k, y, 14+(b+.5)*k, y+h, fill=color, width=0, **o)
        from .derive import runs
        for a, n in r.cuts:
            box(a, a+n-1, 4, 66, T.SURFACE)
            c.create_line(14+(a-.5)*k, 2, 14+(a-.5)*k, 72, fill=T.BORDER_HI)
        for i, (sd, name) in enumerate((("L", "左足の支持"), ("R", "右足の支持"))):
            for a, b in runs(r.touch[sd]):
                box(a, b-1, 50+i*10, 7, "#4F6B8C")
        for h in r.held.values():
            for a, b in runs(h):
                box(a, b-1, 44, 5, T.WARN)
        for f in r.protect:
            box(f, f, 4, 66, "#6E3535")
        for e in v.edits:
            if (e["role"] or v.main) == v.active and not (self.trial and e["id"] == self.trial.get("id")):
                box(*e["range"], 10, 8, T.BORDER_HI)
                box(*e["hold"], 10, 8, T.RIM)
        if self.trial:
            e = self.trial
            box(*e["range"], 22, 16, T.HALO_DEEP)
            box(*e["hold"], 22, 16, T.HALO)
            for f in (*e["range"], *e["hold"]):
                c.create_line(14+f*k, 20, 14+f*k, 40, fill=T.INK, width=2)
        self.beats()
        self.cursor()

    def beats(self):
        """拍の段。丸が拍、ひし形が決め（わざとずらした決めは、その時刻に出る）。小さい縦線は各周の1拍目"""
        c, k = self.track, self.scale()
        whole = [m["frame"] for m in self.live.marks if m["whole"]]
        room = min((b-a for a, b in zip(whole, whole[1:])), default=99)*k
        y = 74+BEATS/2-1
        for m in self.live.marks:
            x = 14+m["frame"]*k
            now = m["frame"] == self.f and self.live.active == self.live.main
            line = T.INK if now else T.HALO if m["pose"] else T.RIM
            r = 8 if room > 22 else 5
            if m["beat"] == 1:
                c.create_line(x, 72, x, 74+BEATS, fill=T.BORDER_HI)
            if m["pose"]:
                c.create_polygon(x, y-r-1, x+r+1, y, x, y+r+1, x-r-1, y, fill=T.HALO_TINT, outline=line, width=2 if now else 1)
            else:
                c.create_oval(x-r, y-r, x+r, y+r, fill=T.SURFACE, outline=line, width=2 if now else 1)
            if room > 22 and m["whole"]:
                c.create_text(x, y, text=f"{m['beat']:g}", fill=T.INK, font=("", 8))

    def cursor(self):
        c = self.track
        c.delete("now")
        x = 14+self.f*self.scale()
        c.create_line(x, 0, x, 74, fill=T.HALO_BRIGHT, tags="now")      # 拍の段には重ねない（番号が読めなくなる）

    def track_down(self, e):
        if not self.live:
            return
        self.stop()
        f = (e.x-14)/self.scale()
        self.grab = None
        if self.live.marks and e.y >= 74:
            m = min(self.live.marks, key=lambda m: abs(m["frame"]-f))
            if abs(m["frame"]-f)*self.scale() < 14:
                self.pick_mark(m)
            self.grab = "beat"
            return
        if self.trial and 18 <= e.y <= 42:
            points = dict(r0=self.trial["range"][0], h0=self.trial["hold"][0], h1=self.trial["hold"][1], r1=self.trial["range"][1])
            # 重なっているときは、外へ引く側を優先する。
            order = sorted(points, key=lambda k: (abs(points[k]-f), k not in (("r0", "h0") if f < points["h0"] else ("r1", "h1"))))
            if abs(points[order[0]]-f)*self.scale() < 10:
                self.grab = order[0]
                return
        self.seek(round(f))

    def track_move(self, e):
        if not self.live:
            return
        f = int(np.clip(round((e.x-14)/self.scale()), 0, self.plan.F-1))
        if not getattr(self, "grab", None):
            self.seek(f)
            return
        if self.grab == "beat":
            return
        t = self.trial
        (r0, r1), (h0, h1), x = t["range"], t["hold"], t["frame"]
        if self.grab == "r0":
            r0 = min(f, h0)
        elif self.grab == "r1":
            r1 = max(f, h1)
        elif self.grab == "h0":
            h0 = max(r0, min(f, x))
        else:
            h1 = min(r1, max(f, x))
        t["range"], t["hold"], self.auto = [r0, r1], [h0, h1], False
        self.fill()
        self.timeline()

    def track_up(self, e):
        if getattr(self, "grab", None):
            beat, self.grab = self.grab == "beat", None
            if not beat and self.trial.get("id"):
                self.apply()

    # ---- 確定・保存 ----
    def verify(self):
        if not self.live or self.checking:
            return
        self.stop()
        run = self.live.verify(self.output.get())
        self.checking = run
        self.check_button.state(["disabled"])
        rev = self.live.rev
        def step():
            if self.drag or self.playing:           # 操作と再生を優先する
                self.after(60, step)
                return
            try:
                t = perf_counter()
                while perf_counter()-t < .02:
                    stage, amount = next(run)
                self.message.set(f"確定の検査   {stage}   {amount:.0%}")
                self.after(1, step)
            except StopIteration:
                self.checking = None
                self.check_button.state(["!disabled"])
                if self.live.checked and self.live.checked["rev"] == rev == self.live.rev:
                    self.result(self.live.checked)
                else:
                    self.message.set("検査の途中で編集が変わったため、古い結果を捨てました。もう一度「確定して検査」を押してください")
                self.request()
            except Exception as err:
                self.checking = None
                self.check_button.state(["!disabled"])
                self.message.set("検査に失敗しました   "+str(err))
        step()

    def result(self, r):
        lines = [f"確定   変えた {r['frames']} コマ   {r['seconds']['total']:.1f} 秒"]
        new = r.get("new", [])
        if "events" in r:
            lines.append(f"表面の新しい破綻候補   {len(new)} 件"+("" if new else "（増えていません）"))
            lines += [f"  {e['frame']} コマ   {e['kind']}   {e.get('part', e.get('bone'))}" for e in new[:6]]
        for who, rows in r.get("objects", {}).items():
            lines += [f"置き物に入っています   {who} の {q['part']} と {q['object']}   {q['first']}〜{q['last']} コマ（最悪 {q['worst']}）" for q in rows]
        if r.get("sole_gap_mm") and r["sole_gap_mm"][1] is not None:
            lines.append("支持足と地形の最大差   {:.2f} → {:.2f} mm".format(*r["sole_gap_mm"]))
        lines += [f"  {e['frame']} コマ   {e['joint']}   関節の範囲外か急な回転" for e in r["joints"][:4]]
        lines += [f"{k}   {'未測定' if x is None else '通過' if x else '要確認'}" for k, x in r.get("task", {}).items()]
        lines += [f"{k} の人物GLB   {x['result']}   表面の差 {x['surface_mm']:.4f} mm" for k, x in r.get("glb", {}).items()]
        lines.append("遮蔽・筋の推定・動画は「設計へ反映」のあと「試算して別案を作成」で計算します")
        self.note(lines)
        self.message.set("確定しました。見た目は、再生と別の角度で確かめてください" if r["ok"] else "確定しました。右下の要確認のコマを見てください")
        self.refresh()

    def save(self):
        if not self.live:
            return
        path = filedialog.asksaveasfilename(parent=self, title="別案を未使用の名前で保存", defaultextension=".json", filetypes=[("設計", "*.json")])
        if path:
            try:
                design.save(Path(path), self.live.plan())
                self.message.set("別案を保存しました   "+path)
            except FileExistsError:
                self.message.set("同じ名前の設計があります。上書きはしません")
            except (OSError, ValueError) as error:
                self.message.set(f"別案を保存できませんでした。編集を残しています。{error}")

    def reflect(self):
        if self.live and self.done:
            self.done(self.live.plan(), self.f)
            self.kept = deepcopy(self.live.edits)
            self.message.set("Motion Studio の設計へ反映しました。「試算して別案を作成」で全編を計算できます")

    def key(self, e):
        if not self.live or isinstance(e.widget, (ttk.Entry, tk.Entry)) and e.keysym not in ("Escape",) and not mac_tk.held(e):
            return
        k = e.keysym.lower()
        if mac_tk.held(e):
            if k == "z":
                self.history(bool(e.state & 1))
            elif k == "y":
                self.history(True)
            elif k == "s":
                self.save()
        elif k == "escape":
            self.cancel()
        elif k == "space":
            self.play()
        elif k in ("left", "right"):
            self.stop()
            self.seek(self.f+(1 if k == "right" else -1))
        elif k in ("bracketleft", "bracketright"):
            self.next_mark(1 if k == "bracketright" else -1)
        elif k == "c":
            self.toggle_clay()
        elif k == "b":
            self.toggle_ghost()
        elif k in "123456":
            self.select(PARTS[int(k)-1][0])

    def toggle_clay(self):
        self.clay = not self.clay
        self.request()

    def toggle_ghost(self):
        self.ghost = not self.ghost
        self.request()

    def close(self):
        if self.thread.is_alive():
            self.message.set("準備の途中です。計算が済むと閉じられます")
            return
        self.stop()
        if self.live and self.done and self.live.edits != self.saved_edits():
            answer = messagebox.askyesnocancel("3D 編集", "編集を Motion Studio の設計へ反映して閉じますか？", parent=self)
            if answer is None:
                return
            if answer:
                self.reflect()
        if self.pending:
            self.after_cancel(self.pending)
        if self.live:
            self.live.close()
            self.live = None
        self.destroy()

    def saved_edits(self):
        """開いた時、または最後に反映した時の編集"""
        return getattr(self, "kept", self.live.edits if not self.live.past else self.live.past[0])
