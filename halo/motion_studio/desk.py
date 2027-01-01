# Copyright (c) 2026 Lida
"""Motion Studio。設計はメモリ上で編集し、計算ごとに独立したプロセスへ渡す。"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from . import design
from .viewer import Viewer
from ..graphics import read_for_save
from ..i18n import t as _t
from ..ui import theme as T
from ..ui.widgets import HaloButton, HaloSection, HaloSegment


def button(parent,text,cmd,icon=None,variant="normal",padx=9,pady=3):
    b = HaloButton(parent,text=text,command=cmd,variant=variant,icon=icon,padx=padx,pady=pady)
    b.pack(side="left",padx=2,pady=2)
    return b


def bar(parent):
    f = ttk.Frame(parent)
    f.pack(fill="x",pady=3)
    return f


def field(parent,title,value="",choices=None):
    f = bar(parent)
    ttk.Label(f,text=title,width=19).pack(side="left")
    v = tk.StringVar(parent,value=value)
    w = ttk.Combobox(f,textvariable=v,values=choices) if choices else ttk.Entry(f,textvariable=v)
    w.pack(fill="x",expand=True,padx=4)
    return v


def modal(root,title,apply):
    win = tk.Toplevel(root)
    win.title(title)
    win.transient(root)
    win.grab_set()
    T.style_toplevel(win)
    controls = ttk.Frame(win)
    controls.pack(side="bottom",fill="x",padx=10,pady=6)
    def commit():
        try:
            apply()
            win.destroy()
        except (ValueError,KeyError,TypeError,OSError) as e:
            messagebox.showerror(title,str(e),parent=win)
    b = ttk.Button(controls,text=_t("反映","Apply"),command=commit,style="Halo.TButton")
    b.pack(side="left",padx=2,pady=3)
    button(controls,_t("キャンセル","Cancel"),win.destroy)
    return win


class Desk:
    def __init__(self,root,project=None,plan=None,out=None):
        self.root,self.project,self.out = root,None,out
        self.plan = deepcopy(design.DEFAULTS) | dict(pace="standard")
        self.process = None
        root.title("Motion Studio  │  LidaHaloEngine")
        root.geometry("1130x775")
        root.minsize(960,660)
        root.protocol("WM_DELETE_WINDOW",self.close)
        T.apply(root)
        self.name = tk.StringVar(root,value=_t("作品の project.json を開いてください","Open a project.json file"))
        def _top_actions(rbar):
            button(rbar,_t("作品を開く","Open Project"),self.choose,icon="open")
            button(rbar,_t("見本","Demo"),self.demo,icon="spark")
            button(rbar,_t("設計 JSON","Plan JSON"),self.edit_json,icon="json")
            self.direct_button = button(rbar,_t("3D で直す","Edit in 3D"),self.direct,icon="cube",variant="crystal")
        hdr = T.header(root,"MOTION  STUDIO",right_builder=_top_actions)
        T.license_bar(hdr,pack=True)
        hdr.pack(fill="x")
        head = tk.Frame(root,bg=T.BG,padx=10,pady=5)
        head.pack(fill="x")
        seg_h = HaloSegment(head)
        seg_h.pack(side="left")
        seg_h.add(_t("設計を読む","Load Plan"),self.read_plan,icon="folder",padx=8,pady=2)
        seg_h.add(_t("別名保存","Save As"),self.save_plan,icon="save",padx=8,pady=2)
        seg_h.add(_t("結果 A を復元","Restore A"),self.restore,icon="undo",padx=8,pady=2)
        tk.Label(head,textvariable=self.name,bg=T.VOID,fg=T.CRYSTAL_BRIGHT,font=T.mono_font(8),
                 anchor="w",padx=8,pady=2,highlightthickness=1,highlightbackground=T.BORDER).pack(
                 side="left",fill="x",expand=True,padx=(10,0))
        self.editor = None
        self.status = tk.StringVar(root,value=_t("計測と見た目の確認は別に行います","Check metrics and visuals separately"))
        T.status_bar(root,textvariable=self.status,padx=12,pady=6)[0].pack(side="bottom",fill="x")
        self.progress = ttk.Progressbar(root,mode="indeterminate")
        self.progress.pack(side="bottom",fill="x")
        split = ttk.Panedwindow(root,orient="horizontal")
        split.pack(fill="both",expand=True,padx=10,pady=(0,6))
        left = ttk.Frame(split,width=418)
        split.add(left,weight=1)
        self.viewer = Viewer(split)
        split.add(self.viewer,weight=2)
        self.run_button = HaloButton(left,text=_t("試算して別案を作成","Simulate Variant"),icon="play",variant="primary",
                                     command=self.start,pady=9,font_size=10,chamfer=5)
        self.run_button.pack(side="bottom",fill="x",pady=(8,2))
        tabs = ttk.Notebook(left)
        tabs.pack(fill="both",expand=True)
        self.tabs = []
        for name in (_t("カット・視線","Shots & Gaze"),_t("作業・演技","Task & Acting"),_t("計測・修正・出力","Audit & Output")):
            page = ttk.Frame(tabs,padding=10)
            tabs.add(page,text=name)
            self.tabs.append(page)
        cuts,acting,tools = self.tabs
        self.list = T.styled_listbox(cuts,height=9,width=38)
        self.list.pack(fill="both",expand=True)
        self.list.bind("<Double-1>",lambda e:self.edit_shot())
        row = bar(cuts)
        seg_c = HaloSegment(row)
        seg_c.pack(side="left",pady=2)
        seg_c.add(_t("編集","Edit"),self.edit_shot,icon="sliders",padx=8,pady=3)
        seg_c.add(_t("追加","Add"),self.add,icon="add",padx=8,pady=3)
        seg_c.add(_t("複製","Dup"),lambda:self.add(True),icon="copy",padx=8,pady=3)
        seg_c.add(_t("削除","Del"),self.remove,icon="remove",padx=8,pady=3)
        row = bar(cuts)
        seg_m = HaloSegment(row)
        seg_m.pack(side="left",pady=1)
        seg_m.add(_t("↑ 前へ","↑ Prev"),lambda:self.move(-1),padx=9,pady=2)
        seg_m.add(_t("↓ 後へ","↓ Next"),lambda:self.move(1),padx=9,pady=2)
        seg_m.add(_t("次のカットとつなぐ","Join Next Shot"),self.join_dialog,icon="add",padx=9,pady=2)
        ttk.Label(cuts,text=_t("表示は元の尺。速度と試算時の尺は「作業・演技」。\nカメラや表情、速度曲線は「設計 JSON」で編集。",
                               "Shows source length. Adjust pace in Task & Acting.\nEdit camera, face & speed curves in Plan JSON.")).pack(anchor="w",pady=8)
        self.pace = tk.StringVar(root)
        self.pace_summary = tk.StringVar(root)
        ttk.Checkbutton(acting,text=_t("日常の基準速度 80%（歩行・会話・運搬）","Standard 80% daily pace (walk/talk/carry)"),variable=self.pace,
                        onvalue="standard",offvalue="source",command=self.preview_pace).pack(anchor="w")
        ttk.Label(acting,textvariable=self.pace_summary,wraplength=355).pack(anchor="w",pady=(3,8))
        self.files = {}
        for key,label in (("task",_t("作業","Task")),("intent",_t("意図","Intent")),("dialogue",_t("会話","Dialogue")),("daily",_t("日常動作","Daily")),("acting",_t("役・感情","Acting"))):
            row = bar(acting)
            v = self.files[key] = tk.StringVar(root)
            ttk.Label(row,textvariable=v,width=14).pack(side="left")
            button(row,label+_t("読込"," Load"),lambda k=key:self.import_data(k))
            button(row,_t("外す","Clear"),lambda k=key:self.attach(k,None))
        self.style = field(acting,_t("運搬の型","Carry Style"),"自然",["自然","慎重","大胆"])
        self.intent = field(acting,_t("運搬の狙い","Carry Intent"),"指定なし",["指定なし","ためらう","決めて動く","確かめる"])
        self.amount = field(acting,_t("狙いの強さ  0〜1","Intent Strength 0-1"))
        row = bar(acting)
        button(row,_t("予備動作・タメ・ツメ・残心など","Timing & Follow-through"),self.style_dialog)
        button(row,_t("役・感情・疲労","Role & Emotion"),self.acting_dialog)
        ttk.Label(acting,text=_t("作業には片手運搬の指示 JSON を使います。\n会話に運搬を加えるときは狙いも選択。\n個別の数値は型と狙いより優先します。",
                                 "Use one-hand carry JSON for Task.\nPick an intent when combining carry & dialogue.\nExplicit values override presets.")).pack(anchor="w",pady=8)
        self.flags = {}
        for key,title in (("body",_t("人体運動・重心・元動作の床反力","Body COM & ground reaction forces")),
                          ("contact",_t("地形・足場と靴底・支持足","Terrain, sole & support foot contact")),
                          ("gait",_t("骨盤・首肩・肩甲骨・支持周期・荷重推定・変形","Pelvis, shoulders, gait cycle & load")),
                          ("muscle",_t("筋負荷の推定と図・運搬荷重","Muscle load estimate & plots")),
                          ("audit",_t("メッシュ・ボーンの破綻検査","Mesh & bone integrity audit")),
                          ("repair",_t("孤立した手首の異常を修正・再検査","Repair isolated wrist spikes")),
                          ("joints",_t("関節・支持の補正（破綻検査が必要）","Joint & support fix (needs audit)")),
                          ("pierce",_t("顔・体・服の貫通補正（数分かかる）","Collision/clip fix (may take min)")),
                          ("touch",_t("道具・人・地面との接触の検査と補正","Prop/actor/ground contact fix")),
                          ("settle",_t("接地補正（支持足・破綻検査が必要）","Foot settle fix (needs audit)")),
                          ("visibility",_t("本番カメラでの遮蔽検査（会話は全役）","Camera occlusion check")),
                          ("video",_t("確認動画  MP4","Preview video MP4")),
                          ("views",_t("4方向と無地  PNG","4-view & clay PNGs")),
                          ("glb",_t("人物 GLB・全コマ再読込","Actor GLB & full reload"))):
            v = self.flags[key] = tk.BooleanVar(root)
            ttk.Checkbutton(tools,text=title,variable=v).pack(anchor="w",pady=2)
        self.values = {k:field(tools,t) for k,t in [
            ("mass_kg",_t("筋推定の体重 kg","Body mass (kg)")),
            ("ipc_gap_mm",_t("IPC 余白 mm","IPC gap (mm)")),
            ("protect",_t("保護コマ  例 3,7","Protected frames (3,7)")),
            ("weights",_t("重み修正の部品名","Weight-fix part")),
            ("surface",_t("表面補正の部品名","Surface-fix part")),
            ("view_frame",_t("確認図のコマ","Snapshot frame")),
        ]}
        ttk.Label(tools,text=_t("空欄は自動または無効。コマは0始まり。\nIPC と手首・重みの修正は通常カット専用。",
                                "Blank = auto/off. Frame indices start at 0.\nIPC/wrist/weight fixes apply to standard shots.")).pack(anchor="w",pady=4)
        self.set_plan(design.inputs(project,plan) if project else self.plan)
        if project:
            self.project = design.source(project)[0]
            self.name.set(str(self.project))

    def set_plan(self,d):
        self.plan = deepcopy(design.DEFAULTS | d)
        d = self.plan
        for k,v in self.flags.items():
            v.set(k in d["tools"] if k not in d else d[k])
        for k,v in self.values.items():
            val = d[k]
            v.set(",".join(map(str,val)) if k=="protect" else "" if val is None else str(val))
        n = len(d["edits"])
        self.direct_button.configure(text=_t(f"3D で直す（{n} 件）",f"Edit in 3D ({n})") if n else _t("3D で直す","Edit in 3D"))
        self.pace.set(d["pace"])
        self.style.set(d["style"])
        for k in self.files:
            self.attach(k,d[k])
        self.refresh()

    def attach(self,k,data):
        self.plan[k] = data
        self.files[k].set(_t("● 設定済み","● Loaded") if data else _t("○ なし","○ None"))
        if k=="intent":
            self.intent.set((data or {}).get("狙い","指定なし"))
            self.amount.set((data or {}).get("強さ",1.))
        if k=="task" and not data:
            self.attach("intent",None)
            self.style.set("自然")
            self.plan["settings"] = {}
        if k in ("task","dialogue"):
            self.preview_pace()

    def collect(self):
        d = deepcopy(self.plan)
        d["pace"] = self.pace.get()
        d["tools"] = [k for k,v in self.flags.items() if k not in d and v.get()]
        for k,v in self.flags.items():
            if k in d:
                d[k] = v.get()
        for k,v in self.values.items():
            val = v.get().strip()
            if k=="protect":
                d[k] = [int(x) for x in val.split(",")] if val else []
            else:
                cast = str if k in ("weights","surface") else int if k=="view_frame" else float
                d[k] = cast(val) if val else None
        d["style"] = self.style.get()
        goal = self.intent.get()
        if goal=="指定なし":
            d["intent"] = None
        else:
            spec = d["intent"] or {}
            if spec.get("狙い") != goal:
                for k in ("先読み秒","注目先"):
                    spec.pop(k,None)
            amount = float(self.amount.get())
            if amount!=1 or "強さ" in spec:
                spec["強さ"] = amount
            d["intent"] = dict(spec,狙い=goal)
        return d

    def preview_pace(self):
        from .pace import apply
        if not self.plan["shots"]:
            self.pace_summary.set("作品を開くと試算時の長さを表示します")
            return
        try:
            actual,info = apply(self.plan | dict(pace=self.pace.get()),None)
            duration = sum(q["seconds"] for q in actual["shots"])
            self.pace_summary.set(f"試算時 {duration:g} 秒　{info['label']}")
        except (KeyError,TypeError,ValueError):
            self.pace_summary.set("カット・作業・会話の設定を確認してください")

    def refresh(self,index=0):
        self.preview_pace()
        self.list.delete(0,"end")
        for i,s in enumerate(self.plan["shots"]):
            m = s.get("motion","既定")
            name = m["type"] if isinstance(m,dict) else m
            self.list.insert("end",f"  {i+1:02}     {s['seconds']:5.2f} 秒      {name}    "+("視線" if s.get("reaction") else ""))
        self.list.selection_set(index)
        self.list.see(index)

    def index(self):
        return (self.list.curselection() or (0,))[0]

    def add(self,clone=False):
        shots = self.plan["shots"]
        i = self.index()
        s = deepcopy(shots[i]) if shots and clone else dict(seconds=2.4,motion=dict(type="idle"))
        names = {q.get("name","").casefold() for q in shots}
        s["name"] = next(f"cut{n:02}" for n in range(1,len(shots)+2) if f"cut{n:02}" not in names)
        j = min(len(shots),i+1)
        shots.insert(j,s)
        self.refresh(j)

    def remove(self):
        shots = self.plan["shots"]
        if len(shots)>1:
            shots.pop(self.index())
            self.refresh()

    def move(self,step):
        i = self.index()
        shots = self.plan["shots"]
        if 0 <= i+step < len(shots):
            shots.insert(i+step,shots.pop(i))
            self.refresh(i+step)

    def edit_shot(self):
        if not self.plan["shots"]:
            return
        i = self.index()
        shot = self.plan["shots"][i]
        m = shot.get("motion","")
        before = m["type"] if isinstance(m,dict) else m
        types = ["idle","walk","run","turn","spin","jump"]
        def apply():
            s = deepcopy(shot)
            s.update(seconds=float(seconds.get()))
            if motion.get()!=before:
                s["motion"] = dict(type=motion.get()) if motion.get() in types else motion.get()
            if use.get():
                s["reaction"] = {k:float(v.get()) for k,v in inputs.items() if v.get().strip()}
            else:
                s.pop("reaction",None)
            self.plan["shots"][i] = s
            self.refresh(i)
        win = modal(self.root,"カットを編集",apply)
        frame = ttk.Frame(win,padding=12)
        frame.pack()
        motion = field(frame,"動き・素材名",before,types)
        seconds = field(frame,"長さ 秒",shot["seconds"])
        use = tk.BooleanVar(win,value="reaction" in shot)
        ttk.Checkbutton(frame,text="合図に視線で反応する",variable=use).pack(anchor="w",pady=10)
        inputs = {k:field(frame,label,shot.get("reaction",{}).get(k,default)) for k,label,default in [
            ("cue","合図 秒",.4),("delay","反応の遅れ 秒",.15),("yaw","横の角度",25),("pitch","縦の角度",0),
            ("hold","静止 秒",0),("return_s","正面に戻る 秒","")]}

    def join_dialog(self):
        """選んだカットと次のカットを1本の動きにする。素材は別のプロセスで作る"""
        from . import link
        if self.process is not None:
            raise ValueError("計算が終わってからつないでください")
        project = self.require()
        i = self.index()
        if i+1 >= len(self.plan["shots"]):
            raise ValueError("後ろに続くカットがありません。つなぐ2つのカットの、前の方を選んでください")
        plan = design.inputs(project,self.collect())
        fps = (design.source(project)[1].get("movie") or {}).get("fps",24)
        def apply():
            recipe = link.recipe(plan,i,name.get(),link.WAYS.get(how.get(),""),float(sec.get()) if sec.get().strip() else None,
                                 float(turn.get() or 0),fps)
            self.join(plan,i,recipe,fps)
        win = modal(self.root,f"{i+1} 番と {i+2} 番のカットをつなぐ",apply)
        frame = ttk.Frame(win,padding=12)
        frame.pack()
        name = field(frame,"動きの名前","つなぎ")
        how = field(frame,"つなぎ方",next(iter(link.WAYS)),list(link.WAYS))
        sec = field(frame,"つなぎの長さ 秒")
        turn = field(frame,"次の動きの向き 度","0")
        lost = link.dropped(plan,i)
        ttk.Label(frame,wraplength=360,text="2つのカットは1つになります。長さが空欄なら自動で決めます。\nMotionBricks が無いPCでは、計算のつなぎを使います。"
                  +(f"\n後ろのカットの次の指定は残りません：{'、'.join(lost)}" if lost else "")).pack(anchor="w",pady=8)

    def join(self,plan,i,recipe,fps):
        from . import link
        def done(data):
            self.set_plan(link.merged(plan,i,data["motion"],data["seconds"],fps))
            self.list.selection_clear(0,"end")
            self.list.selection_set(i)
            q = data["joins"][0]
            self.status.set(f"{data['motion']} を作りました（{q.get('作り方','')}、{data['seconds']:g} 秒）。「試算して別案を作成」で確かめられます")
        self.temp = TemporaryDirectory()
        file = Path(self.temp.name)/"join.json"
        file.write_text(json.dumps(recipe,ensure_ascii=False),"utf8")
        self.launch([sys.executable,"-m","halo","join",str(file)],"カットをつないでいます",done,"カットをつなげませんでした")

    def style_dialog(self):
        from ..performance import PRESETS
        def apply():
            self.plan["settings"] = {k:(int if k=="静止" else float)(v.get())
                                     for k,v in entries.items() if v.get().strip()}
        win = modal(self.root,"演技の上書き値",apply)
        frame = ttk.Frame(win,padding=12)
        frame.pack()
        ttk.Label(frame,text="括弧内は型の値。空欄は型と狙いから計算します。").pack()
        entries = {k:field(frame,f"{k}  ({v})",self.plan["settings"].get(k,""))
                   for k,v in PRESETS.get(self.style.get(),PRESETS["自然"]).items()}

    def acting_dialog(self):
        from ..acting.panel import show
        show(self,modal,field)

    def demo(self):
        from ..core.geom import ROOT
        folder = ROOT/"projects"/"motion_studio"
        self.set_plan(design.inputs(folder,design.read(folder/"reaction.json") | dict(pace="standard")))
        self.project = folder/"project.json"
        self.name.set(str(self.project))

    def choose(self):
        path = filedialog.askopenfilename(title="作品の project.json を開く",filetypes=[("作品","*.json")])
        if path:
            self.set_plan(design.initial(path))
            self.project = Path(path)
            self.name.set(path)

    def import_data(self,key):
        path = filedialog.askopenfilename(filetypes=[("指示","*.json")])
        if path:
            self.attach(key,design.read(path))

    def read_plan(self):
        path = filedialog.askopenfilename(filetypes=[("設計","*.json")])
        if path:
            self.set_plan(design.inputs(self.require(),design.read(path)))

    def restore(self):
        r = self.viewer.data
        if not r:
            raise ValueError("先に結果を開いてください")
        project = Path(r["project"])
        self.set_plan(design.inputs(project,r["plan"]))
        self.project = project
        self.name.set(str(project))

    def require(self):
        if not self.project:
            raise ValueError("先に作品を開いてください")
        return self.project

    def save_plan(self):
        d = design.inputs(self.require(),self.collect())
        name = filedialog.asksaveasfilename(title="未使用の名前で保存",defaultextension=".json")
        if name:
            design.save(Path(name),d)
            self.status.set("保存済み   "+name)

    def edit_json(self):
        project = self.require()
        def apply():
            self.set_plan(design.inputs(project,read_for_save(editor.get("1.0","end"))))
        win = modal(self.root,"設計 JSON",apply)
        editor = T.styled_text(win,width=78,height=32,undo=True)
        editor.pack(fill="both",expand=True)
        editor.insert("1.0",design.encode(self.collect()))

    def direct(self):
        """MP27・28。開いている結果のコマから、3D画面で手足・腰・視線を直す"""
        from .direct_view import Editor
        if self.editor is not None and self.editor.winfo_exists():
            self.editor.lift()
            return
        plan = design.inputs(self.require(),self.collect())
        r = self.viewer.data
        frame = self.viewer.f if r and Path(r["project"])==Path(self.project).resolve() else 0
        def done(d,f):
            self.set_plan(d)
            self.status.set(f"直接編集 {len(d['edits'])} 件を設計へ反映しました。「試算して別案を作成」で全編を計算します")
        self.editor = Editor(self.root,self.project,plan,frame,done)

    def start(self):
        if self.process is not None:
            return
        d = design.inputs(self.require(),self.collect())
        self.temp = TemporaryDirectory()
        plan = Path(self.temp.name)/"plan.json"
        design.save(plan,d)
        cmd = [sys.executable,"-m","halo","motion-studio",str(self.project),"--plan",str(plan)]
        if self.out:
            cmd.extend(["--out",str(self.out)])
        def done(data):
            self.viewer.show(Path(data["out"]))
            self.status.set("保存先   "+data["out"])
        self.launch(cmd,"計算中   "+self.project.parent.name+"   •   開始時の設計で別案を作成しています",done,"試算を完了できませんでした")
        self.out = None

    def launch(self,cmd,text,done,failed):
        """別のプロセスで計算し、終わったら done へ結果を渡す。self.temp は終わった時に片付ける"""
        self.done,self.failed = done,failed
        self.log_path = Path(self.temp.name)/"log.txt"
        self.log = self.log_path.open("w+b")
        self.process = subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                env=dict(os.environ,HALO_STUDIO_PROGRESS="1",PYTHONIOENCODING="utf-8",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        self.status.set(text)
        self.progress.start()
        self.run_button.state(["disabled"])
        self.root.after(250,self.poll)

    def poll(self):
        if self.process.poll() is None:
            messages = [line[5:] for line in self.log_path.read_text("utf8",errors="replace").splitlines()
                        if line.startswith("MP14 ")]
            if messages:
                self.status.set("計算中   •   "+messages[-1])
            self.root.after(250,self.poll)
            return
        self.process = None
        self.run_button.state(["!disabled"])
        self.progress.stop()
        self.log.seek(0)
        log = self.log.read().decode("utf8","replace")
        self.log.close()
        self.temp.cleanup()
        self.status.set(self.failed)
        try:
            data = json.loads(log[log.rfind("\n{")+1:])        # 途中の表示の後にある、最後の結果
        except ValueError:
            raise ValueError(log[-1200:]) from None
        if not data.get("ok") and "out" not in data:
            raise ValueError(data.get("error","計算エラー"))
        self.done(data)

    def close(self):
        if self.process is not None:
            self.status.set("計算中です。保存後に閉じてください")
            return
        if self.editor is not None and self.editor.winfo_exists():
            self.editor.close()
            if self.editor.winfo_exists():
                return
        self.viewer.release()
        self.root.destroy()


def open_desk(project=None,plan=None,out=None):
    root = tk.Tk()
    root.report_callback_exception = lambda kind,e,tb:messagebox.showerror("Motion Studio",str(e),parent=root)
    Desk(root,project,plan,out)
    root.mainloop()
