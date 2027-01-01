# Copyright (c) 2026 Lida
"""3Dに印とひとことを付ける画面。描画と面の読み取りはエンジン（halo/notes.py の Scene）、操作部はTk。"""
import ctypes
import subprocess
import sys

import numpy as np
from . import notes as N
from .core import mac_tk
from .core.geom import ROOT
from .i18n import t as _t
from .ui import theme as T
from .ui.widgets import HaloButton, HaloSection, HaloSegment, ViewportFrame

BG, PANEL, FIELD, FG, SOFT, ON, OFF = T.BG, T.SURFACE, T.VOID, T.INK, T.INK_DIM, T.HALO, T.RAISED
TOOLS = [("turn", "回す", "V"), ("pin", "ピン", "1"), ("trace", "なぞる", "2"), ("area", "囲む", "3"), ("ideal", "理想の線", "4")]
TOOL_ICON = {"turn": "rotate", "pin": "pin", "trace": "trace", "area": "area", "ideal": "curve"}
HINT = {"turn": "ドラッグで回す", "pin": "気になる所をクリック", "trace": "体の上をドラッグでなぞる", "area": "気になる範囲をドラッグで囲む", "ideal": "こうなってほしい線をドラッグで描く（体の外にも描けます）"}
VIEWS = [("正面", 0), ("斜め前", 40), ("左の横", 90), ("斜め後ろ", 145), ("後ろ", 180), ("右の横", -90)]
STATE = {"未対応": T.WARN, "まだ": T.ERR, "直した": T.HALO, "OK": T.OK, "消えた": T.OK, "保留": T.INK_DIM}


HINT_EN = {"turn": "Drag to orbit", "pin": "Click on the model", "trace": "Drag across the surface", "area": "Drag to circle an area", "ideal": "Drag to draw an ideal line"}


class Panel:
    def __init__(s, root, folder):
        import tkinter as tk
        from tkinter import ttk
        s.tk, s.root, s.folder, s.scene = tk, root, folder, None; s.k = root.winfo_fpixels("1i") / 96
        s.tool, s.marks, s.path, s.current, s.drag, s.job, s.fine, s.building, s.stamp, s.photo, s.saved = "turn", [], [], None, None, None, None, None, None, None, True
        px = s.px = lambda v: int(round(v * s.k)); root.title(f"3D Notes  │  {folder.name}  │  LidaHaloEngine"); root.geometry(f"{min(px(1280), root.winfo_screenwidth() - 60)}x{min(px(820), root.winfo_screenheight() - 120)}"); root.minsize(px(940), px(600))
        T.apply(root)

        Button = mac_tk.button(tk)
        def button(p, text, f, icon=None, variant=None, padx=9, pady=3, **k):
            bg_ = k.pop("bg", OFF)
            v = variant or ("active" if bg_ == ON else "warn" if bg_ == T.WARN else "normal")
            k.pop("fg", None)
            return HaloButton(p, text=text, command=f, variant=v, icon=icon,
                              padx=padx, pady=pady, **k)
        def label(p, text, **k): return tk.Label(p, text=text, bg=p["bg"], fg=k.pop("fg", SOFT), anchor="w", **k)
        s.button = button

        def _top_right(rbar):
            s.rebuild_button = button(rbar, _t("人物を組み直す", "Rebuild Actor"), s.rebuild, icon="refresh", padx=10, pady=3)
            s.rebuild_button.pack(side="left")
        hdr = T.header(root, "3D  NOTES", subtitle_text=folder.name, right_builder=_top_right, compact=True)
        T.license_bar(hdr, pack=True)
        hdr.pack(fill="x")
        top = tk.Frame(root, bg=BG, padx=px(12), pady=px(6)); top.pack(fill="x"); s.tools = {}
        seg_tools = HaloSegment(top); seg_tools.pack(side="left")
        _tool_en = {"turn": "Orbit", "pin": "Pin", "trace": "Trace", "area": "Area", "ideal": "Ideal"}
        for n, t, key in TOOLS: s.tools[n] = seg_tools.add(f"{_t(t, _tool_en[n])} {key}", lambda n=n: s.use(n), icon=TOOL_ICON[n], padx=px(9), pady=px(3))
        s.undo_button = button(top, _t("印を1つ戻す", "Undo Mark"), s.undo, icon="undo"); s.undo_button.pack(side="left", padx=(px(10), 0))
        s.hint = label(top, "", fg=T.CRYSTAL_BRIGHT); s.hint.pack(side="left", padx=px(14))

        bar = tk.Frame(root, bg=PANEL, padx=px(12), pady=px(6)); bar.pack(fill="x", side="bottom")
        tk.Frame(root, bg=T.BORDER, height=1).pack(fill="x", side="bottom")
        seg_views = HaloSegment(bar); seg_views.pack(side="left")
        _view_en = {"正面": "Front", "斜め前": "3/4 F", "左の横": "Left", "斜め後ろ": "3/4 B", "後ろ": "Back", "右の横": "Right"}
        for t, y in VIEWS: seg_views.add(_t(t, _view_en.get(t, t)), lambda y=y: s.look_from(y), padx=px(7), pady=px(2))
        s.opened = False
        s.pose, s.face, s.look = (tk.StringVar(value=v) for v in ("立ち", "なし", "色つき"))
        for t, t_en, v, L, w in (("姿勢", "Pose", s.pose, ["立ち"], 12), ("表情", "Face", s.face, list(N.FACES), 13), ("見た目", "Look", s.look, ["色つき", "無地", "つや"], 7)):
            label(bar, _t(t, t_en)).pack(side="left", padx=(px(12), px(4))); c = ttk.Combobox(bar, textvariable=v, values=L, state="readonly", width=w); c.pack(side="left"); c.bind("<<ComboboxSelected>>", lambda e: s.choose())
            if t == "姿勢": s.pose_box = c
        s.group = {}
        for g, g_en in (("髪", "Hair"), ("羽と飾り", "Wings/Deco")): v = s.group[g] = tk.BooleanVar(value=True); tk.Checkbutton(bar, text=_t(g, g_en), variable=v, command=s.choose, bg=PANEL, fg=FG, selectcolor=FIELD, activebackground=PANEL, activeforeground=ON, bd=0).pack(side="left", padx=(px(12), 0))

        side_outer = tk.Frame(root, bg=BG, padx=px(10), pady=px(8), width=px(340)); side_outer.pack(side="right", fill="y"); side_outer.pack_propagate(False)
        sec_new = HaloSection(side_outer, _t("指摘内容", "Note Detail"), tag="NOTE", pady=(0, px(8)), pad=(px(10), px(7)))
        side_n = sec_new.body
        s.head = label(side_n, _t("新しい指摘", "New Note"), fg=ON, font=T.ui_font(11, "bold")); s.head.pack(fill="x")
        s.reply = label(side_n, "", fg=STATE["直した"], justify="left", wraplength=px(296)); s.reply.pack(fill="x")
        def text(title, h): label(side_n, title).pack(fill="x", pady=(px(7), px(2))); t = tk.Text(side_n, height=h, bg=FIELD, fg=FG, insertbackground=ON, relief="flat", wrap="word", padx=px(8), pady=px(5), undo=True, highlightthickness=1, highlightbackground=T.BORDER, highlightcolor=T.HALO_DEEP); t.pack(fill="x"); t.bind("<<Modified>>", s.typed); return t
        s.text, s.want = text(_t("気になる所", "Issue / Observation"), 4), text(_t("どうしてほしいか（なくてもよい）", "Desired fix (optional)"), 3)
        row = tk.Frame(side_n, bg=PANEL); row.pack(fill="x", pady=(px(8), px(2))); s.save_button = button(row, _t("保存  Ctrl+S", "Save Ctrl+S"), s.save, icon="save", bg=ON); s.save_button.pack(side="left"); s.new_button = button(row, _t("新規", "New"), s.fresh, icon="add"); s.new_button.pack(side="left", padx=px(4)); s.delete_button = button(row, _t("消す", "Del"), s.delete, icon="remove"); s.delete_button.pack(side="right")
        s.judge = tk.Frame(side_n, bg=PANEL); button(s.judge, _t("OK（直った）", "OK (Fixed)"), lambda: s.mark("OK"), icon="check", bg=ON).pack(side="left"); button(s.judge, _t("まだ", "Not Yet"), lambda: s.mark("まだ")).pack(side="left", padx=px(6))

        sec_list = HaloSection(side_outer, _t("指摘の一覧", "Notes Queue"), tag="QUEUE", expand=True, pady=(0, 0), pad=(px(10), px(7)))
        side_l = sec_list.body
        s.count = label(side_l, _t("指摘の一覧", "Notes Queue"), justify="left", fg=T.RIM, font=T.ui_font(9)); s.count.pack(fill="x", pady=(0, px(4)))
        row = tk.Frame(side_l, bg=PANEL); row.pack(fill="x", pady=(0, px(4))); s.filter = {}
        for t, t_en, on in (("自動の印", "Auto marks", True), ("終わった物", "Resolved", False)): v = s.filter[t] = tk.BooleanVar(value=on); tk.Checkbutton(row, text=_t(t, t_en), variable=v, command=s.refresh, bg=PANEL, fg=FG, selectcolor=FIELD, activebackground=PANEL, activeforeground=ON, bd=0).pack(side="left", padx=(0, px(10)))
        box = tk.Frame(side_l, bg=PANEL); box.pack(fill="both", expand=True); sb = tk.Scrollbar(box); sb.pack(side="right", fill="y")
        s.list = tk.Listbox(box, relief="flat", bd=0, highlightthickness=1, highlightbackground=T.BORDER, bg=FIELD, fg=FG, selectbackground=T.HALO_TINT, selectforeground=ON, activestyle="none", exportselection=False, yscrollcommand=sb.set); s.list.pack(side="left", fill="both", expand=True); sb.configure(command=s.list.yview); s.list.bind("<<ListboxSelect>>", s.pick)

        status_wrap, s.status = T.status_bar(root, padx=px(12), pady=px(5)); status_wrap.pack(fill="x", side="bottom")
        vp = ViewportFrame(root, bg="#e8eaee"); vp.pack(fill="both", expand=True, padx=(px(10), 0), pady=(px(2), px(8)))
        c = s.canvas = tk.Canvas(vp.inner, bg="#e8eaee", highlightthickness=0); c.pack(fill="both", expand=True); c.bind("<Configure>", lambda e: s.request()); c.bind("<Button-1>", s.down); c.bind("<B1-Motion>", s.move); c.bind("<ButtonRelease-1>", s.up); mac_tk.wheel(c, s.zoom); mac_tk.camera(c, s.cam_down, s.cam_move)
        root.bind("<KeyPress>", s.key); mac_tk.closing(root, s.close); s.use("turn"); s.refresh(); s.open(); s.watch()

    # 人物

    def open(s):
        try: s.scene = N.Scene(s.folder)
        except FileNotFoundError: s.rebuild(); return
        s.pose_box.configure(values=list(s.scene.poses)); s.look.set("つや" if s.scene.usual == "luster" else "色つき") if not s.opened else None; s.opened = True; s.choose(); s.fresh_state()      # 最初に開いたときだけ、作品のふだんの見た目にする

    def fresh_state(s):
        old = s.scene.old(); s.rebuild_button.configure(bg=T.WARN if old else OFF, fg=T.INK_ON_HALO if old else FG); s.say(f"この人物は {s.scene.built} に組んだものです。" + (f"その後に作品が変わっています（{'・'.join(old[:3])}）。新しい形で見るには「人物を組み直す」" if old else "作品の最新の形です"))

    def rebuild(s):
        if s.building: return
        s.log = open(ROOT / "work/notes_build.txt", "w+", encoding="utf8", errors="replace"); s.building = subprocess.Popen([sys.executable, "-X", "utf8", "-W", "ignore", "-m", "halo", "notes", str(s.folder), "--build"], cwd=ROOT, stdout=s.log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)); s.rebuild_button.configure(state="disabled", text="組んでいます…"); s.say("人物を組んでいます（数分）。" + ("その間も、今の人物で指摘を付けられます" if s.scene else "終わると表示します"))

    def built(s):
        code = s.building.returncode; s.building = None; s.log.seek(0); tail = s.log.read().strip().splitlines(); s.log.close(); s.rebuild_button.configure(state="normal", text="人物を組み直す")
        if code: s.say("人物を組めませんでした：" + (tail[-1] if tail else "work/notes_build.txt を見てください")); return
        if s.scene is None: s.open(); return
        v = s.scene.view(); s.scene.load(); s.pose_box.configure(values=list(s.scene.poses)); s.scene.go(v); s.scene.warm(); s.fresh_state(); s.request()

    def version(s):
        try:
            info = (s.folder / "notes.json").stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def watch(s):
        try:
            if s.building and s.building.poll() is not None: s.built()
            if s.version() != s.stamp: s.refresh()
        except (ValueError, OSError) as error:
            s.say(str(error))
        finally:
            s.root.after(1200, s.watch)

    def say(s, t): s.status.configure(text=t)

    # 見え方

    def choose(s):
        q = s.scene
        if q is None: return
        q.pose_name, q.face, q.look_name, q.hidden = s.pose.get(), s.face.get(), {"色つき": "toon", "つや": "luster"}.get(s.look.get(), "clay"), {g for g, v in s.group.items() if not v.get()}; q.warm(); s.canvas.focus_set(); s.request()

    def look_from(s, yaw):
        if s.scene: s.scene.yaw, s.scene.pitch = float(yaw), 4.; s.request()

    def request(s):
        if s.job is None: s.job = s.root.after_idle(s.draw)

    def draw(s, fine=False):
        from PIL import Image, ImageTk
        s.job = None; c = s.canvas; w, h = c.winfo_width(), c.winfo_height()
        if s.scene is None or min(w, h) < 40: return
        if s.fine: s.root.after_cancel(s.fine); s.fine = None
        s.photo = ImageTk.PhotoImage(Image.fromarray(s.scene.draw((w, h), 2 if fine else 1)), master=c); c.delete("all"); c.create_image(0, 0, image=s.photo, anchor="nw"); s.overlay(fine)
        if not fine: s.fine = s.root.after(220, lambda: s.draw(True))

    def overlay(s, fine=True):
        """印を重ねる。止まっている時は、体の向こう側の印を薄くする"""
        c = s.canvas; c.delete("mark")
        for m in s.marks:
            W = s.scene.points(m)
            if not len(W): continue
            U, front = s.scene.project(W); col = N.COLORS[m["kind"]]; hid = fine and m["kind"] != "ideal" and not s.scene.seen(W).any(); r = s.px(7)
            if m["kind"] == "pin":
                for x, y in U: c.create_oval(x - r, y - r, x + r, y + r, fill="" if hid else col, outline=col if hid else "white", width=s.px(2), tags="mark")
            elif len(U) > 1:
                L = [float(v) for q in (list(U) + ([U[0]] if m["kind"] == "area" else [])) for v in q]; k = dict(tags="mark", capstyle="round", joinstyle="round")
                if not hid: c.create_line(*L, fill="white", width=s.px(6), **k)
                c.create_line(*L, fill=col, width=s.px(2 if hid else 3), **(dict(k, dash=(4, 4)) if hid else k))
        if len(s.path) > 1: c.create_line(*[v for q in s.path for v in q], fill=N.COLORS.get(s.tool, "#e8325a"), width=s.px(3), tags="mark")

    # 操作

    def use(s, n):
        s.tool = n; [b.configure(variant="active" if k == n else "segment") for k, b in s.tools.items()]; s.hint.configure(text=_t(HINT[n], HINT_EN[n]) + "    （" + ("" if n == "turn" else _t("右ドラッグ：回す　", "Right-drag: orbit  ")) + mac_tk.words(s.root, _t("中ドラッグ：ずらす　ホイール：寄る）", "Middle-drag: pan  Wheel: zoom)"))); s.canvas.configure(cursor="fleur" if n == "turn" else "crosshair")

    def down(s, e):
        s.canvas.focus_set()
        if s.scene is None: return
        if s.tool == "turn": s.cam_down(e, 3)
        elif s.tool == "pin":
            h = s.scene.hit((e.x, e.y))
            if h: s.put(dict(kind="pin", at=[h]))
            else: s.say("体の上をクリックしてください")
        else: s.path = [(e.x, e.y)]

    def move(s, e):
        if s.tool == "turn": s.cam_move(e)
        elif s.path:
            s.path.append((e.x, e.y)); a, b = s.path[-2:]; s.canvas.create_line(*a, *b, fill=N.COLORS[s.tool], width=s.px(3), tags="mark")

    def up(s, e):
        if not s.path: return
        path, s.path = s.path, []; near = None
        if len(path) < 3: s.overlay(); return
        if s.tool == "ideal": near = next((h["world"] for h in map(s.scene.hit, path[::max(1, len(path) // 12)]) if h), None)      # 線がまたぐ体の奥行きに置く
        m = s.scene.stroke(s.tool, path, near)
        if m: s.put(m)
        else: s.say("体の上に掛かっていません"); s.overlay()

    def put(s, m):
        s.marks = s.marks + [m]; s.saved = False; s.overlay(); s.say(N.where(m.get("inside") or m.get("at") or [], s.scene.scale) if m["kind"] != "ideal" else "理想の線を付けました"); s.buttons()

    def undo(s):
        if s.marks: s.marks = s.marks[:-1]; s.saved = False; s.overlay(); s.buttons()

    def cam_down(s, e, n=None): s.drag = e.x, e.y, n or e.num

    def cam_move(s, e):
        if not s.drag or s.scene is None: return
        x, y, n = s.drag; dx, dy = e.x - x, e.y - y; s.drag = e.x, e.y, n; q = s.scene
        if n == 3: q.yaw = (q.yaw - dx * .4 / s.k + 180) % 360 - 180; q.pitch = float(np.clip(q.pitch + dy * .3 / s.k, -45, 85))
        else: q.target = q.target + q.matrices()[1][:2, :3].T @ np.array([-dx, dy]) * q.dist * 2 * np.tan(np.radians(N.FOV / 2)) / q.size[1]
        s.request()

    def zoom(s, e):
        """カーソルの下を中心に寄る"""
        q = s.scene
        if q is None: return
        a = np.array(q.free((e.x, e.y))); q.dist = float(np.clip(q.dist * .88 ** (e.delta / 120), .35, 14)); b = np.array(q.free((e.x, e.y))); q.target = q.target + a - b; s.request()

    def key(s, e):
        k = e.keysym.upper(); typing = e.widget in (s.text, s.want)
        if mac_tk.held(e):
            if k == "S": s.save(); return "break"
            if k == "Z" and not typing: s.undo()
        elif k == "ESCAPE": s.path = []; s.canvas.focus_set(); s.scene and s.overlay()
        elif not typing: [s.use(n) for n, _, q in TOOLS if k == q]

    # 指摘

    def typed(s, e):
        if e.widget.edit_modified(): e.widget.edit_modified(False); s.saved = False; s.buttons()

    def fill(s, t, v): t.delete("1.0", "end"); t.insert("1.0", v); t.edit_modified(False); s.root.update_idletasks()

    def content(s): return s.text.get("1.0", "end").strip(), s.want.get("1.0", "end").strip()

    def leave(s):
        """書きかけがあれば聞く → 続けてよいか"""
        if s.saved or not (s.marks or any(s.content())): return True
        from tkinter import messagebox
        a = messagebox.askyesnocancel("指摘", "書きかけの指摘を保存しますか？", parent=s.root)
        return False if a is None else s.save() if a else True

    def fresh(s, ask=True):
        if ask and not s.leave(): return
        s.current, s.marks = None, []; s.fill(s.text, ""); s.fill(s.want, ""); s.saved = True; s.list.selection_clear(0, "end"); s.head.configure(text="新しい指摘"); s.reply.configure(text=""); s.judge.pack_forget(); s.scene and s.overlay(); s.buttons()

    def save(s):
        t, w = s.content()
        if s.scene is None: return False
        if not s.marks and not t: s.say("印を付けるか、ひとことを書いてください"); return False
        v = s.scene.view() if s.current is None or s.moved() else s.current["view"]
        try:
            n = N.keep(s.scene, s.current["number"] if s.current else None,
                       t, w, s.marks, view=v, expected=s.current)
        except (OSError, ValueError, RuntimeError) as error:
            s.say(str(error))
            return False
        s.current, s.saved = n, True
        s.refresh()
        if s.current == n:
            s.show(n); s.say(f"#{n['number']} を保存しました")
        return True

    def moved(s):
        """保存した視点から動かしたか"""
        a, b = s.scene.view(), s.current["view"]; return any(a[k] != b.get(k) for k in a if k != "aspect")

    def refresh(s):
        stamp = s.version()
        A = N.read(s.folder)
        if s.version() != stamp:
            raise ValueError("指摘の更新中です。一覧を読み直します")
        auto = lambda n: n.get("source") == "auto"; s.notes = sorted((n for n in A if (s.filter["自動の印"].get() or not auto(n)) and (s.filter["終わった物"].get() or n["status"] not in N.DONE)), key=lambda n: (auto(n), -n.get("score", 0), n["number"])); s.list.delete(0, "end")
        for i, n in enumerate(s.notes): s.list.insert("end", f" #{n['number']}  {'自動' if auto(n) else 'あなた'}・{n['status']}  {n['text'] or '（印だけ）'}"); s.list.itemconfigure(i, fg=STATE[n["status"]])
        k = lambda L, *q: sum(n["status"] in q for n in L); U, M = [n for n in A if not auto(n)], [n for n in A if auto(n)]; s.count.configure(text=f"あなたの印　未対応 {k(U, *N.OPEN)}・確かめ待ち {k(U, '直した')}・OK {k(U, 'OK')}\n自動の印　未対応 {k(M, *N.OPEN)}・消えた {k(M, '消えた')}・保留 {k(M, '保留')}")
        if s.current:
            n = next((n for n in A if n["number"] == s.current["number"]), None)
            # 更新時刻は分単位。同じ分に直した本文や印も実際の値で照合する。
            changed = n is None or any(n.get(k) != s.current.get(k) for k in
                                       ("text", "want", "marks", "view", "built", "scale", "image_sha256"))
            if changed and not s.saved:
                number = s.current["number"]
                s.current = None
                s.list.selection_clear(0, "end")
                s.head.configure(text=f"新しい指摘（#{number} の下書き）")
                s.reply.configure(text="")
                s.judge.pack_forget()
                s.say(f"#{number} が別の画面で変更または削除されました。下書きは新しい指摘として保存できます")
            elif n is None:
                s.fresh(False)
            elif changed:
                s.show(n)
            else:
                if n in s.notes: s.list.selection_set(s.notes.index(n))
                if n != s.current: s.current = n; s.about(n)
        s.stamp = stamp
        s.buttons()

    def pick(s, e=None):
        i = s.list.curselection()
        if not i: return
        n = s.notes[i[0]]
        if s.current and n["number"] == s.current["number"]:
            if s.saved: s.show(n)
            return
        if not s.leave(): s.refresh(); return
        s.show(n)

    def show(s, n):
        """指摘した時の視点・姿勢・印へ戻す"""
        s.current, s.marks = n, list(n["marks"]); s.fill(s.text, n["text"]); s.fill(s.want, n.get("want", "")); s.saved = True; s.list.selection_clear(0, "end"); i = next((i for i, q in enumerate(s.notes) if q["number"] == n["number"]), None)
        if i is not None: s.list.selection_set(i); s.list.see(i)
        s.about(n)
        if s.scene: s.scene.go(n["view"]); q = s.scene; q.warm(); s.pose.set(q.pose_name); s.face.set(q.face); s.look.set({"toon": "色つき", "luster": "つや"}.get(q.look_name, "無地")); [v.set(g not in q.hidden) for g, v in s.group.items()]; s.request()
        s.buttons()

    def about(s, n):
        s.head.configure(text=f"#{n['number']}   {n['status']}"); s.reply.configure(text=("AIの返事：" + n["say"]) if n.get("say") else "")
        s.judge.pack(fill="x", after=s.reply, pady=s.px(6)) if n["status"] in ("直した", "まだ", "OK") else s.judge.pack_forget()

    def mark(s, status):
        if not s.current: return
        try:
            s.current = N.change(s.folder, s.current["number"], expected=s.current, status=status)
        except (ValueError, OSError) as error:
            s.say(str(error))
            return
        s.about(s.current)
        s.refresh()

    def delete(s):
        from tkinter import messagebox
        note = s.current
        if not note or not messagebox.askyesno("指摘", f"#{note['number']} を消しますか？元には戻せません。", parent=s.root):
            return
        if s.current != note:
            s.say("確認中に指摘が変わったため削除を中止しました")
            return
        try:
            N.remove(s.folder, note["number"], expected=note)
        except (ValueError, OSError) as error:
            s.say(str(error))
            return
        s.current = None; s.fresh(False); s.refresh()

    def buttons(s):
        hot = not s.saved
        s.undo_button.configure(state="normal" if s.marks else "disabled"); s.delete_button.configure(state="normal" if s.current else "disabled"); s.save_button.configure(bg=ON if hot else OFF, fg=T.INK_ON_HALO if hot else FG, activebackground=T.HALO_BRIGHT if hot else T.HOVER, activeforeground=T.INK_ON_HALO if hot else FG, highlightbackground=ON if hot else T.BORDER)

    def close(s):
        if s.leave(): s.root.destroy()


def window(folder, script=None):
    """script(panel) を渡すと、試験用に外から操作する"""
    import tkinter as tk
    try: ctypes.windll.shcore.SetProcessDpiAwareness(1)      # 拡大表示の画面で、絵をぼかさない
    except (AttributeError, OSError): pass
    root = tk.Tk(); p = Panel(root, N.folder_of(folder))
    if script: root.after(300, lambda: script(p))
    root.mainloop(); return p
