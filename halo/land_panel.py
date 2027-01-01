"""地形編集の操作部。経路はドラッグで移動、線上のクリックで挿入する。"""
import tkinter as tk
from tkinter import ttk
import numpy as np
from .land_tools import Sketch
from .ui import theme as T
from .ui.widgets import HaloSegment


class LandPanel:
    def __init__(self,p,button,label):
        self.p=p
        self.sk=Sketch(p.view)
        bar=tk.Frame(p.root,bg=T.SURFACE,padx=12,pady=5)
        bar.pack(fill="x")
        seg=HaloSegment(bar)
        seg.pack(side="left")
        self.buttons={}
        for k,title,ic in (("raise","盛る","terrain"),("lower","削る","lower"),("level","水平","level"),("river","川","river"),("path","道","road")):
            b=seg.add(title,lambda k=k:self.start(k),icon=ic,padx=8,pady=3)
            self.buttons[k]=b
        self.paths=ttk.Combobox(bar,state="readonly",width=10)
        self.paths.pack(side="left",padx=6)
        self.paths.bind("<<ComboboxSelected>>",lambda _:self.start("path"))
        self.radius=tk.StringVar(value="1.8")
        self.power=tk.StringVar(value="0.35")
        self.fields=[]
        for text,var in (("半径/幅 m",self.radius),("高低差 m",self.power)):
            tk.Label(bar,text=text,bg=T.SURFACE,fg=T.INK_DIM,font=T.ui_font(9)).pack(side="left",padx=(6,3))
            entry=tk.Entry(bar,width=6,textvariable=var,justify="right",bg=T.VOID,fg=T.CRYSTAL_BRIGHT,
                           insertbackground=T.HALO,relief="flat",font=T.mono_font(9),
                           highlightthickness=1,highlightbackground=T.BORDER)
            entry.pack(side="left",ipady=3)
            self.fields.append(entry)
        button(bar,"確定",self.commit,icon="check",variant="primary",padx=10,pady=3).pack(side="right",padx=2)
        button(bar,"中止",self.cancel,icon="undo",padx=8,pady=3).pack(side="right",padx=2)
        button(bar,"点を削除",self.remove,icon="remove",padx=8,pady=3).pack(side="right",padx=2)
        self.reload()

    def reload(self):
        w=self.p.ed.raw.get("world",{})
        self.slots=[i for i,v in enumerate(w.get("items",[])) if v["type"]=="path"]+[None]
        self.paths.configure(values=[f"道路 {i+1}" for i in range(len(self.slots)-1)]+["＋ 新しい道"])
        self.paths.current(0)

    def message(self,msg):self.p.status.configure(text=msg)

    def start(self,k):
        p=self.p
        if p.dragging:return
        if self.sk.pending:
            self.message("先に地形の変更を確定するか、中止してください")
            if self.sk.mode=="path":self.paths.current(self.slots.index(self.sk.slot))
            return
        p.stop()
        if p.ed.time is not None:p.view.seek(None)
        previous=self.sk.mode
        try:
            self.sk.begin(k,self.slots[self.paths.current()] if k=="path" else None)
        except ValueError as e:
            self.cancel()
            self.message(str(e))
            return
        if self.sk.route or previous in ("river","path"):self.radius.set(f"{self.sk.width:g}")
        for code,b in self.buttons.items():
            on=code==k
            b.configure(bg=T.HALO if on else T.RAISED,fg=T.INK_ON_HALO if on else T.INK,
                        activebackground=T.HALO_BRIGHT if on else T.HOVER,
                        activeforeground=T.INK_ON_HALO if on else T.INK)
        for b in p.buttons.values():
            b.configure(bg=T.RAISED,fg=T.INK,activebackground=T.HOVER,activeforeground=T.INK)
        p.canvas.focus_set()
        if not self.sk.route and p.view.distance>45:
            p.view.distance=24.
            p.view.pitch=56.
            p.view.target[2]=p.ed.world.ground.surface(*p.view.target[:2])
        if self.sk.route and self.sk.nodes:
            xy=np.asarray(self.sk.nodes)
            center=xy.mean(0)
            p.view.target=np.r_[center,p.ed.world.ground.surface(*center)]
            p.view.distance=max(7.,float(np.linalg.norm(xy-center,axis=1).max())*3.4)
            p.view.pitch=72.
        elif self.sk.route:
            p.view.pitch=72.
            p.view.distance=min(55.,p.view.distance)
            p.view.target[2]=p.ed.world.ground.surface(*p.view.target[:2])
        p.sync("点をドラッグして移動、破線上で挿入、空いた所で末尾に追加。Enterで確定" if self.sk.route else
               "地面をドラッグ。水平は始点の高さ。複数の筆跡をEnterでまとめて確定、Escで中止")

    def values(self):
        w=float(self.radius.get())
        if not np.isfinite(w):raise ValueError("半径または幅を確認してください")
        if not self.sk.route:
            if not .25<=w<=30:raise ValueError("半径は0.25〜30 mです")
            if self.sk.mode!="level":
                a=float(self.power.get())
                if not 0<a<=12:raise ValueError("高低差は0より大きく12 m以下です")
                self.sk.amount=a
        elif w!=self.sk.width:self.sk.pending=True
        self.sk.width=w

    def pointer(self,event,what):
        s=self.sk
        if s.mode is None:return False
        try:
            xy=(event.x,event.y)
            if what=="down":
                self.p.canvas.focus_set()
                self.values()
                s.start(xy)
            elif what=="motion":
                if s.drag is None:return True
                s.move(xy)
            else:
                if s.drag is None:return True
                s.drag=None
            self.p.request()
        except ValueError as e:self.message(str(e))
        return True

    def hover(self,event):
        s=self.sk
        if not s.mode or s.route:return
        c=self.p.canvas
        c.delete("brush")
        try:
            self.values()
            s.tip=s.hit((event.x,event.y))
            if s.tip is not None:s.ring(c,s.tip,s.width)
        except ValueError as e:self.message(str(e))

    def finish(self):
        self.sk.reset()
        for b in self.buttons.values():
            b.configure(bg=T.RAISED,fg=T.INK,activebackground=T.HOVER,activeforeground=T.INK)
        self.p.tool("G")
        self.p.view.reset()
        self.p.sync()

    def cancel(self):
        if self.sk.mode:self.finish()

    def remove(self):
        if not self.sk.mode:return
        self.sk.remove()
        self.p.request()

    def commit(self):
        if not self.sk.mode:return
        try:
            self.values()
            self.message("地形と配置を組み立てています…")
            self.p.root.update_idletasks()
            self.sk.commit()
        except (ValueError,OSError,RuntimeError) as e:
            self.message(str(e))
            return
        self.reload()
        self.finish()
        w=self.p.ed.world
        self.message(f"地形を反映    橋 {len(w.bridges)} 本    Ctrl+S で保存    "+" ".join(w.notes[:1]))

