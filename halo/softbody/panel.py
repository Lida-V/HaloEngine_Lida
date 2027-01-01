"""人物の3D確認画面から開く物理設定。ゲームへの採用は専用ボタンだけで行う。"""
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog

from . import settings as cfg

BG = "#121d30"
CARD = "#1b2b42"
TEXT = "#f2f7ff"
DIM = "#b7cbe0"
MINT = "#65e5cc"


def attach(panel):
    def open_editor():
        old = getattr(panel,"physics",None)
        if old and old.win.winfo_exists():
            old.win.lift()
        else:
            try:
                panel.physics = Editor(panel.root,panel.folder)
            except (OSError,ValueError) as exc:
                panel.say(str(exc))
    bar = panel.rebuild_button.master
    panel.physics_button = panel.button(bar,"物理演算",open_editor,padx=12,pady=3)
    panel.physics_button.pack(side="left",before=panel.rebuild_button,padx=(0,8))


class Editor:
    def __init__(self,parent,folder):
        self.folder = Path(folder)
        self.actor = cfg.character(self.folder)
        self.scene = cfg.scene_key(cfg.project(self.folder))
        self.win = win = tk.Toplevel(parent,bg=BG)
        win.title("人物の物理演算  |  "+self.folder.name)
        win.transient(parent)
        self.state = tk.StringVar(win)
        self.master = {}
        self.values = {}
        self.slots = {}
        self.old = None
        self.allowed = []
        self.raw = self.files()
        def label(box,text,size=10,color=TEXT,**kw):
            return tk.Label(box,bg=box["bg"],fg=color,text=text,font=("Yu Gothic UI",size),anchor="w",**kw)
        def button(box,text,action,primary=False):
            return tk.Button(box,text=text,command=lambda:self.act(action),relief="flat",bd=0,
                             bg=MINT if primary else "#304766",fg=BG if primary else TEXT,
                             activebackground="#95f2e1",activeforeground=BG,padx=10,pady=5,
                             font=("Yu Gothic UI",10),cursor="hand2")
        def entry(box,key,width):
            v = self.values[key] = tk.StringVar(win)
            return tk.Entry(box,textvariable=v,width=width,bg=BG,fg=TEXT,insertbackground=TEXT,
                            relief="flat",font=("Yu Gothic UI",10),highlightthickness=1,
                            highlightbackground="#405773",highlightcolor=MINT)
        def check(box,store,key):
            v = store[key] = tk.BooleanVar(win)
            return tk.Checkbutton(box,variable=v,command=self.summary,bg=CARD,fg=MINT,
                                  selectcolor=BG,activebackground=CARD,activeforeground=MINT)
        title=tk.Frame(win,bg=BG)
        title.pack(fill="x",padx=20,pady=(14,10))
        label(title,"物理演算   /   "+self.folder.name,15).pack(side="left")
        button(title,"押して試す",self.preview).pack(side="right")
        button(title,"設定を読み込む",self.import_file).pack(side="right",padx=8)

        grid=tk.Frame(win,bg=CARD,padx=12,pady=9)
        grid.pack(fill="x",padx=20)
        for i,t in enumerate(("対象部位","揺れ","手指の接触","衣服の部品名（任意）","ゲーム 揺れ","ゲーム 接触","衣服も揺らす")):
            label(grid,t,10,MINT if i>=4 else DIM).grid(row=0,column=i,padx=9,pady=(0,5))
        for row,(a,name) in enumerate(cfg.LABELS.items(),1):
            label(grid,name,11).grid(row=row,column=0,padx=8,sticky="w")
            for j,kind in enumerate(("sway","touch")):
                if kind=="sway" and a not in cfg.SWAY:
                    continue
                key = kind+"."+a
                check(grid,self.master,key).grid(row=row,column=j+1)
                check(grid,self.slots,key).grid(row=row,column=j+4)
            if a in cfg.SWAY:
                check(grid,self.slots,"follow."+a).grid(row=row,column=6)
            entry(grid,a,22).grid(row=row,column=3,pady=2,ipady=2)
        label(grid,"左右の袖の例   Halo_Sleeve{side}     ・     手指の接触は自分の左右の手を判定",9,DIM).grid(
            row=7,column=0,columnspan=6,sticky="w",padx=8,pady=(5,0))
        opts=tk.Frame(win,bg=CARD,pady=9,padx=12)
        opts.pack(fill="x",padx=20,pady=(8,0))
        for i,(k,title) in enumerate((("inertia","揺れ倍率"),("depth_mm","押す上限 mm"),
                                      ("release_ms","戻り ms"),("friction","映像の摩擦"))):
            label(opts,title,10,DIM).grid(row=0,column=2*i,padx=6)
            entry(opts,k,5).grid(row=0,column=2*i+1,ipady=2)
        check(opts,self.master,"volume").grid(row=0,column=8,padx=(9,0))
        label(opts,"映像の体積保持",10,DIM).grid(row=0,column=9)
        row=tk.Frame(win,bg=BG)
        row.pack(fill="x",padx=20,pady=10)
        entry(row,"text",37).pack(side="left",ipady=5,fill="x",expand=True)
        button(row,"指示を試す",self.suggest).pack(side="left",padx=8)
        button(row,"人物設定を保存",self.save,True).pack(side="right")
        label(win,"ゲームの負荷管理",12,MINT).pack(anchor="w",padx=20)
        label(win,"人物設定だけでは起動しません。ゲームに採用する列を選び、保存後に許可してください。",10,DIM).pack(anchor="w",padx=20)
        gate=tk.Frame(win,bg=CARD,padx=10,pady=10)
        gate.pack(fill="x",padx=20,pady=(7,0))
        for k,title in (("limit","件数上限 1〜6"),("budget_ms","時間予算 ms")):
            label(gate,title).pack(side="left",padx=7)
            entry(gate,k,5).pack(side="left",ipady=2)
        button(gate,"選択分をゲームに許可",self.approve).pack(side="right")
        button(gate,"ゲームを無効化",self.disable).pack(side="right",padx=7)
        label(win,"",10,MINT,textvariable=self.state,wraplength=730,justify="left",height=2).pack(
            fill="x",padx=20,pady=(7,10))
        self.values["limit"].set("3")
        self.values["budget_ms"].set("3")
        self.put(cfg.defaults(self.actor))
        self.act(self.load)

    def files(self):
        return tuple((self.folder/name).read_bytes() if (self.folder/name).exists() else None
                     for name in (cfg.PROFILE,cfg.POLICY))

    def act(self,fn):
        try:
            fn()
        except (OSError,ValueError,TypeError,KeyError) as exc:
            self.state.set(str(exc))

    def put(self,p):
        for key,v in self.master.items():
            if key=="volume":
                v.set(p[key])
            else:
                kind,a = key.split(".")
                v.set(a in p[kind])
        for k in ("friction","inertia","depth_mm","release_ms"):
            self.values[k].set(p[k])
        for a in cfg.LABELS:
            self.values[a].set(", ".join(cfg.worn(p["layers"].get(a,""))))

    def get(self):
        p = cfg.defaults(self.actor)
        for k in ("friction","inertia","depth_mm","release_ms"):
            p[k] = float(self.values[k].get())
        for key,v in self.master.items():
            if key=="volume":
                p[key] = v.get()
            elif v.get():
                kind,a = key.split(".")
                p[kind].append(a)
        # 揺れに付いて動く服が複数のときは、コンマで区切って並べる。
        for a in cfg.LABELS:
            names = [n.strip() for n in self.values[a].get().split(",") if n.strip()]
            if names:
                p["layers"][a] = names[0] if len(names)==1 else names
        return cfg.validate(p,self.actor)

    def load(self):
        self.old = cfg.load(self.folder)
        self.put(self.old)
        active = cfg.approved(self.folder,self.actor)
        if active:
            _,gate = active
            self.allowed = gate["allow"]
            for k in ("limit","budget_ms"):
                self.values[k].set(gate[k])
            for key,v in self.slots.items():
                v.set(key in gate["allow"])
        self.summary()

    def summary(self):
        count = sum(v.get() for k,v in self.slots.items() if not k.startswith("follow."))
        saved = "、".join(self.allowed) or "なし"
        self.state.set(f"保存済みの許可　{saved}　/　選択中 {count} 件。時間予算を3回連続で超えると停止します。")

    def check(self):
        if (self.files()!=self.raw or cfg.character(self.folder)!=self.actor
                or self.scene!=cfg.scene_key(cfg.project(self.folder))):
            raise ValueError("別の編集を検出しました。パネルを開き直してください")

    def save(self):
        self.check()
        p = self.get()
        cfg.save(self.folder,p)
        self.old = p
        self.raw = self.files()
        self.allowed = []
        try:
            active = cfg.approved(self.folder,self.actor)
        except (OSError,ValueError) as exc:
            self.state.set("人物設定を保存しました。ゲームへの適用は無効です。"+str(exc))
            return
        if active:
            self.allowed = active[1]["allow"]
        self.state.set("人物設定を保存しました。設定が変わった場合はゲームの許可を選び直してください。")

    def approve(self):
        self.check()
        p = self.get()
        if p!=self.old:
            raise ValueError("先に人物設定を保存してください")
        keys = [k for k,v in self.slots.items() if v.get()]
        keys += ["layers."+a for a in p["layers"] if "touch."+a in keys]
        cfg.authorize(self.folder,keys,float(self.values["budget_ms"].get()),int(self.values["limit"].get()))
        self.raw = self.files()
        self.allowed = keys
        self.state.set("ゲームに許可しました    /    "+"、".join(keys))

    def disable(self):
        self.check()
        cfg.disable(self.folder)
        self.allowed = []
        self.raw = self.files()
        for v in self.slots.values():
            v.set(False)
        self.state.set("ゲームでの自動適用を解除しました。人物設定は維持します。")

    def import_file(self):
        name = filedialog.askopenfilename(parent=self.win,filetypes=[("人物の物理設定","*.json")])
        if name:
            self.put(cfg.validate(cfg.read(Path(name)),self.actor))
            self.state.set("候補を読み込みました。未保存です。")

    def suggest(self):
        from ..production.soft_settings import edit
        self.put(edit(self.actor,self.get(),self.values["text"].get()))
        self.state.set("候補を画面に反映しました。人物設定とゲームの許可は未変更です。")

    def preview(self):
        p = self.get()
        subprocess.Popen([sys.executable,"-m","halo.softbody.touch",str(self.folder),
                          "--depth",str(p["depth_mm"])])
