"""静止姿勢の肌を画面から押して試す。左長押し、右ドラッグで回転、ホイールで拡大。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from .. import spec
from ..core.geom import Tree, unit
from ..core.render import look_at
from ..film.camera import direction
from ..film.output_match import Frames
from ..stage import Stage
from .actor import Mesh, _cut, install, skin_faces
from .press import PRESETS, Press, graph, step

LABELS = dict(face="頬",chest="胸",seat="お尻",skin="肌",thigh="太もも",upper_arm="二の腕")


class Section:
    """押した点の法線を含む平面で実三角形を切る。縦横とも同じ縮尺。"""
    def __init__(self,x,delta,patch):
        normal = patch.normal(x)
        axis = np.eye(3)[np.argmin(abs(normal))]
        tangent = unit(np.cross(normal,axis))
        basis = np.stack((tangent,normal,np.cross(tangent,normal)),axis=1)
        self.base = ((x[patch.faces]-x[patch.center])@basis)*1000
        self.move = (delta[patch.faces]@basis)*1000
        self.span = max(8.,np.max(abs(self.base[:,:,0])))

    def lines(self,amount,width,height):
        a = self.base+amount*self.move
        b = np.roll(a,1,axis=1)
        mask = (a[:,:,2]>=0)!=(b[:,:,2]>=0)
        # 切断面が開いた境界辺と一致し、全点が片側にある場合もその辺を出す。
        on = (a[:,:,2]==0)&(b[:,:,2]==0)&(a[:,:,2]>=0).all(axis=1)[:,None]
        p,q = a[mask],b[mask]
        line = p[:,:2]+(q[:,:2]-p[:,:2])*(p[:,2]/(p[:,2]-q[:,2]))[:,None]
        line = np.vstack((line,np.stack((a[on,:2],b[on,:2]),axis=1).reshape(-1,2)))
        pixels = line*[1,-1]*(width*.46/self.span)+[width/2,height*.38]
        return pixels.reshape(-1,4)

    def image(self,amount,width,height):
        from PIL import Image,ImageDraw
        out = Image.new("RGB",(width,height),"#112238")
        draw = ImageDraw.Draw(out)
        draw.line((width/2,0,width/2,height),"#354b62")
        for weight,color in [(0,"#9aafc3"),(amount,"#52e9cd")]:
            for segment in self.lines(weight,width,height):
                draw.line(tuple(segment),color,max(2,width//180))
        return out


class View:
    def __init__(self, project, size=(580,720)):
        data = json.loads((Path(project)/"project.json").read_text("utf-8-sig"))
        data["movie"] = dict(size=list(size),fps=24,shots=[dict(seconds=.5,motion=dict(type="idle"),
                             camera=dict(target="body",size=.74,lens=60))])
        cfg = spec.normalize(data)
        self.stage = s = Stage(cfg,project,world=False)
        self.plan = s.plan(cfg["movie"]["shots"],24,list(size))
        self.cam = self.plan.cams[0]
        self.frames = Frames(s,self.plan)
        surface = next(q for q in self.frames.person if q.part is s.base.face)
        self.skin = Mesh(surface,s.scale,skin_faces(s))
        self.x = self.skin.points(self.frames.pose(0))
        self.tree = Tree(self.x,self.skin.faces)
        self.edges = graph(self.skin.rest,self.skin.faces)
        self.clothes = []
        for item in self.frames.person:
            if item is surface or item.weights is None or not any(m.role=="cloth" for m in item.part.mats):
                continue
            mesh = Mesh(item,s.scale)
            self.clothes.append((mesh,cKDTree(mesh.rest)))
        self.focus = self.cam.point[0].copy()
        self.distance = float(np.linalg.norm(self.cam.eye[0]-self.focus))
        self.yaw,self.pitch = 0.,3.
        self.stack = ExitStack()
        self.preview = self.plan
        self.depth = 0.
        self.pose()

    def pose(self):
        self.cam.eye[0] = self.focus+self.distance*direction(self.yaw,self.pitch)
        self.cam.view[0] = look_at(self.cam.eye[0],self.focus)

    def pick(self, u, v):
        """0〜1の画面位置から非表示部分を含む肌へ光線を当て、手前の三角形の頂点を選ぶ。"""
        proj = self.cam.proj(0)
        ray = unit(np.array([(2*u-1)/proj[0,0],(1-2*v)/proj[1,1],-1.]) @ self.cam.view[0,:3,:3])
        eye = self.cam.eye[0]
        dist,t = self.tree.ray(eye,ray)
        if t<0:
            return None
        tri = self.skin.faces[int(t)]
        return int(tri[np.argmin(np.linalg.norm(self.x[tri]-(eye+float(dist)*ray),axis=1))])

    def screen(self, i):
        return self.cam.screen(self.x[i],0)

    def clear(self):
        self.stack.close()
        self.preview = self.plan
        self.depth = 0.

    def select(self, options, volume=True, cloth=True):
        self.clear()
        p = Press(self.stage,self.skin,self.edges,options)
        clothes = []
        if cloth:
            points = self.skin.rest[p.patch.ids]
            clothes = [q for q,tree in self.clothes if tree.query(points)[0].min()<.012]
        cfg = dict(volume=volume,contact=dict(gap_mm=1,iterations=8))
        try:
            keys,sample,delta = _cut(self.frames,0,1,self.skin,clothes,[],cfg,.012,[p],held=True)
        except ValueError as exc:
            if "近接点がありません" not in str(exc):
                raise
            clothes = []
            keys,sample,delta = _cut(self.frames,0,1,self.skin,clothes,[],cfg,.012,[p],held=True)
        self.preview = self.stack.enter_context(install(self.stage,self.plan,keys))
        self.depth = sample["press_0_mm"]
        self.section = Section(self.x,delta,p.patch)
        self.center = p.patch.center
        self.hz = p.hz
        self.settings = dict(enabled=True,volume=volume,max_mm=12,presses=[dict(options,vertex=p.info["vertex"])])
        if clothes:
            self.settings.update(clothing=[q.name for q in clothes],contact=cfg["contact"])
        return self.depth

    def draw(self, amount=0.):
        if self.preview is not self.plan:
            self.preview.w["SB01.0"][0] = np.clip(amount,0,1)
        return self.stage.draw(self.preview,0)


def show(project,initial_depth=3.):
    import tkinter as tk
    from tkinter import filedialog,ttk
    from PIL import Image,ImageTk

    view = View(project)
    win = tk.Tk()
    win.title("LidaHalo  |  肌の押し込み")
    width,height = view.plan.size
    canvas = tk.Canvas(win,width=width,height=height,highlightthickness=0,cursor="crosshair")
    canvas.grid(row=0,column=0)
    image = canvas.create_image(0,0,anchor="nw")
    panel = ttk.Frame(win,padding=18)
    panel.grid(row=0,column=1,sticky="ns")
    area,side = tk.StringVar(value="face"),tk.StringVar(value="L")
    depth,radius = tk.DoubleVar(value=initial_depth),tk.IntVar(value=24)
    volume,cloth = tk.BooleanVar(value=True),tk.BooleanVar(value=True)
    state = tk.StringVar(value="画面の肌を長押し")
    started = released = None
    previous = None
    drag = None

    def paint(amount=0.):
        canvas.photo = ImageTk.PhotoImage(Image.fromarray(view.draw(amount)))
        canvas.itemconfigure(image,image=canvas.photo)
        canvas.delete("point")
        if view.preview is not view.plan:
            canvas.section = ImageTk.PhotoImage(view.section.image(amount,234,96))
            canvas.create_image(8,height-104,image=canvas.section,anchor="nw",tags="point")
            canvas.create_text(18,height-20,anchor="w",text="肌の断面　灰  元の形　緑  現在",
                               fill="white",tags="point")
        if amount>.01:
            x,y = view.screen(view.center)*[width,height]
            canvas.create_oval(x-10,y-10,x+10,y+10,outline="#13eddb",width=2,tags="point")
            state.set(f"中心のへこみ  {view.depth*amount:.2f} mm")

    def press(event=None):
        nonlocal started,released,previous
        k = area.get()
        options = dict(area=k,side=side.get(),depth_mm=depth.get(),radius_mm=radius.get())
        if event is not None:
            i = view.pick(event.x/width,event.y/height)
            if i is None:
                state.set("肌の上で押してください")
                return
            options["vertex"] = int(view.skin.index[i])
        started = released = previous = None
        try:
            view.select(options,volume.get(),cloth.get())
        except ValueError as exc:
            paint()
            state.set(str(exc))
            return
        started = time.monotonic()

    def release(event=None):
        nonlocal released
        if started is not None and released is None:
            released = max(.08,time.monotonic()-started)

    def tick():
        nonlocal started,previous
        if started is not None:
            t = time.monotonic()-started
            value = step(t,view.hz)
            if released is not None:
                value -= step(t-released,view.hz)
            if released is not None and t>released and value<.0001:
                started = None
                paint()
                state.set("復元完了  0.00 mm")
            elif previous is None or abs(previous-value)>.0005:
                paint(value)
                previous = value
        win.after(16,tick)

    def reset():
        nonlocal started
        started = None
        view.clear()
        view.focus = view.cam.point[0].copy()
        view.distance = view.stage.base.height*view.stage.scale*2.4
        view.yaw,view.pitch = 0.,3.
        view.pose()
        paint()
        state.set("画面の肌を長押し")

    def orbit(event):
        nonlocal drag
        if drag is not None:
            view.yaw += (event.x-drag[0])*.5
            view.pitch = np.clip(view.pitch+(event.y-drag[1])*.35,-75,75)
            view.pose()
            paint(previous or 0. if started is not None else 0.)
        drag = event.x,event.y

    def zoom(event):
        inward = event.num==4 or event.delta>0
        i = view.pick(event.x/width,event.y/height)
        if i is not None and inward:
            view.focus = view.x[i]
        view.distance = np.clip(view.distance*(.78 if inward else 1/.78),.24,6)
        view.pose()
        paint(previous or 0. if started is not None else 0.)

    def preset():
        r,d,_ = PRESETS[area.get()]
        radius.set(r)
        depth.set(d)

    def save():
        if not hasattr(view,"settings"):
            state.set("先に試す位置を選んでください")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json",initialfile="press.json")
        if path:
            Path(path).write_text(json.dumps(view.settings,ensure_ascii=False,indent=2),"utf8")
            state.set("試写用に0.5秒の押し込みを保存")

    ttk.Label(panel,text="局所押し込み",font=("",16,"bold")).pack(anchor="w",pady=8)
    ttk.Label(panel,text="左長押しで押す・離すと復元\n右ドラッグで回転\nホイールでカーソル位置を拡大").pack(anchor="w",pady=8)
    for name,label in LABELS.items():
        ttk.Radiobutton(panel,text=label,value=name,variable=area,command=preset).pack(anchor="w")
    row = ttk.Frame(panel)
    row.pack(anchor="w",pady=6)
    for name,label in [("L","本人の左"),("R","右")]:
        ttk.Radiobutton(row,text=label,value=name,variable=side).pack(side="left")
    for text,var,lo,hi in [("深さ  mm",depth,.5,12),("半径  mm",radius,10,100)]:
        tk.Scale(panel,label=text,orient="horizontal",from_=lo,to=hi,variable=var,
                 resolution=.1 if var is depth else 1,length=205).pack(anchor="w")
    ttk.Checkbutton(panel,text="体積を保つ",variable=volume).pack(anchor="w")
    ttk.Checkbutton(panel,text="近い衣装も押す",variable=cloth).pack(anchor="w")
    button = ttk.Button(panel,text="選択部位を押す（長押し）")
    button.pack(fill="x",pady=8)
    button.bind("<ButtonPress-1>",lambda e:press())
    button.bind("<ButtonRelease-1>",release)
    ttk.Button(panel,text="全身に戻す",command=reset).pack(fill="x")
    ttk.Button(panel,text="最後の設定を保存",command=save).pack(fill="x",pady=6)
    ttk.Label(panel,textvariable=state,wraplength=210).pack(anchor="w",pady=6)
    canvas.bind("<ButtonPress-1>",press)
    canvas.bind("<ButtonRelease-1>",release)
    def begin(event):
        nonlocal drag
        drag = event.x,event.y
    canvas.bind("<ButtonPress-3>",begin)
    canvas.bind("<B3-Motion>",orbit)
    for event in ("<MouseWheel>","<Button-4>","<Button-5>"):
        canvas.bind(event,zoom)
    win.bind("<FocusOut>",release)
    try:
        paint()
        tick()
        win.mainloop()
    finally:
        view.clear()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("--depth",type=float,default=3.)
    args = parser.parse_args()
    show(args.project,args.depth)
