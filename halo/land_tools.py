"""配置窓での筆跡と通過点。確定するまでは作品にも履歴にも書かない。"""
from copy import deepcopy
import numpy as np
from .world.routes import River,river_cfg,sample
from .world.sculpt import Stroke,check


def reroute(ed,nodes,width):
    world=ed.raw['world']
    cfg=dict(world.get("river",{}),points=nodes,width=width)
    new=River(river_cfg(cfg))
    old=getattr(ed.world.ground,"river",None)
    if ed.world.ground.profile!="stream":raise ValueError("川は stream の場面で描いてください")
    changes=dict(river=cfg)
    fx=deepcopy(world.get("surfaces",{}))
    if fx.get("fluid"):
        center=new.at(new.L*.5)
        fx.update(fluid_x=float(center[0]),fluid_y=float(center[1]))
        changes["surfaces"]=fx
    # 自動配置の瀬だけ追従させる。手で置いた岩や配置キーには触れない。
    from .world.landscape import project
    seed=ed.world.ground.seed
    def defaults(r):
        plan={} if r is None else dict(river=r.cfg)
        data=project("stream",seed=seed,plan=plan)
        return {it["id"]:it for it in data["world"]["items"] if it.get("id","").startswith("bank_")}
    before,after=defaults(old),defaults(new)
    items=deepcopy(world.get("items",[]))
    for it in items:
        k=it.get("id")
        if k in after and k in before and it==before[k]:it.update(after[k])
    if items!=world.get("items",[]):changes["items"]=items
    ed.landscape(**changes)


class Sketch:
    def __init__(self,view):
        self.view=view
        self.ed=view.ed
        self.reset()
    def reset(self):
        self.mode=None
        self.nodes=[]
        self.slot=None
        self.selected=self.drag=None
        self.pending=False
        self.tip=None
        self.width=1.8
        self.amount=.35
        self.strokes=[]

    def begin(self,mode,slot=None):
        self.reset()
        self.mode=mode
        self.slot=slot
        self.ed.select(None)
        if mode=="river":
            if self.ed.world.ground.profile!="stream":raise ValueError("川は stream の場面で編集してください")
            r=getattr(self.ed.world.ground,"river",None)
            if r:
                self.nodes=deepcopy(r.cfg['points'])
                self.width=r.cfg["width"]
            else:self.width=3.4
        elif mode=="path" and slot is not None:
            it=self.ed.raw["world"]["items"][slot]
            path=next(p for p in self.ed.world.paths if p.it["_source"][0]==slot)
            self.width=path.w
            if "points" in it:self.nodes=deepcopy(it["points"])
            else:
                n=2 if not it.get("curve") else min(24,max(3,int(path.S[-1]/2)))
                self.nodes=path.P[np.linspace(0,len(path.P)-1,n).astype(int)].tolist()

    @property
    def route(self):return self.mode in ("path","river")

    def hit(self,xy):
        eye,d=self.view.ray(xy)
        tree=self.ed.world.ground.tri
        if tree is None:return None
        dist,index=tree.ray(eye,d)
        if index<0:return None
        p=eye+float(dist)*d
        if max(abs(p[:2]))>600:return None
        return p

    def projected(self,points):
        q=np.asarray(points)
        z=self.ed.world.ground.surface(*q.T)
        return self.view.project(np.c_[q,z])

    def start(self,xy):
        p=self.hit(xy)
        if p is None:raise ValueError("地面の上を指定してください")
        if self.route:
            i=len(self.nodes)
            if i:
                uv=self.projected(self.nodes)
                d=np.linalg.norm(uv-xy,axis=1)
                if min(d)<13:
                    self.selected=self.drag=int(d.argmin())
                    return
                if i>1:
                    v=np.diff(uv,axis=0)
                    t=np.clip(((xy-uv[:-1])*v).sum(1)/np.maximum(1e-9,(v*v).sum(1)),0,1)
                    dist=np.linalg.norm(uv[:-1]+v*t[:,None]-xy,axis=1)
                    if min(dist)<10:i=int(dist.argmin())+1
            self.nodes.insert(i,p[:2].tolist())
            self.selected=self.drag=i
        else:
            value=float(p[2]) if self.mode=="level" else self.amount*(-1 if self.mode=="lower" else 1)
            stroke=dict(mode="level" if self.mode=="level" else "lift",points=[p[:2].tolist()],
                        radius=self.width,value=value)
            check([stroke])
            self.strokes.append(stroke)
            self.drag=0
        self.pending=True

    def move(self,xy):
        p=self.hit(xy)
        self.tip=p
        if self.drag is None or p is None:return
        if self.route:self.nodes[self.drag]=p[:2].tolist()
        else:
            nodes=self.strokes[-1]["points"]
            if np.linalg.norm(p[:2]-nodes[-1])<self.width*.08:return
            if len(nodes)>=512:return
            nodes.append(p[:2].tolist())
            try:check([self.strokes[-1]])
            except ValueError:
                nodes.pop()
                raise
        self.pending=True

    def remove(self):
        if self.route:
            if not self.nodes:return
            self.nodes.pop(-1 if self.selected is None else self.selected)
            self.selected=None
            self.pending=True
        elif self.strokes:
            self.strokes.pop()
            self.pending=bool(self.strokes)
            self.preview()

    def preview(self):
        part=self.view.parts.get("world.ground")
        if self.route or part is None:return
        v=part.V.copy()
        for row in self.strokes:v[:,2]=Stroke(row).apply(*v.T)
        self.view.renderer.add(part,V=v)

    def commit(self):
        if not self.pending:return
        w=self.ed.raw.get("world",{})
        if self.mode=="river":reroute(self.ed,self.nodes,self.width)
        elif self.mode=="path":
            items=deepcopy(w.get("items",[]))
            if self.slot is None:items.append(dict(type="path",kind="gravel"))
            it=items[-1 if self.slot is None else self.slot]
            for k in ("at","turn","curve","length","to","scale"):it.pop(k,None)
            it.update(points=deepcopy(self.nodes),width=self.width)
            self.ed.landscape(items=items)
        else:self.ed.landscape(brushes=w.get("brushes",[])+self.strokes)
        self.reset()

    def ring(self,c,p,r):
        a=np.linspace(0,np.pi*2,48)
        uv=self.projected(p[:2]+r*np.c_[np.cos(a),np.sin(a)])
        if np.max(abs(uv))<1e6:c.create_line(*uv.ravel(),fill="#ffdc85",width=2,tags="brush")

    def overlay(self,c):
        if not self.mode:return
        if not self.route:
            if self.tip is not None:self.ring(c,self.tip,self.width)
            return
        if not self.nodes:return
        xy=self.projected(self.nodes)
        ink="#62e5ff" if self.mode=="river" else "#ffd085"
        if len(xy)>1:
            from .world.routes import points
            try:q=sample(points(self.nodes,"経路"),.25,self.width,"経路")
            except ValueError:q=np.asarray(self.nodes);ink="#fb776a"
            uv=self.projected(q)
            if np.max(abs(uv))<1e6:
                c.create_line(*uv.ravel(),fill="#1c2e37",width=5)
                c.create_line(*uv.ravel(),fill=ink,width=3,arrow="last")
                c.create_line(*xy.ravel(),fill="#ffffff",dash=(3,5))
        for i,(x,y) in enumerate(xy):
            if abs(x)+abs(y)>1e6:continue
            r=10 if self.selected==i else 8
            c.create_oval(x-r,y-r,x+r,y+r,fill="white" if self.selected==i else ink,outline="#203541",width=2)
            c.create_text(x,y,text=str(i+1),fill="#162531",font=("Segoe UI",9,"bold"))

