# Copyright (c) 2027 Lida
"""左右の下眼瞼に蓄えた余剰の涙を肌の滴へ受け渡す。量はmg、時間は秒。"""
from dataclasses import dataclass,replace
import numpy as np
from .surface import bary,unit
from ..wetting.contact import evaluate

MODES = ("off","well","single","blink","cry","sob")


@dataclass(frozen=True)
class Settings:
    mode: str = "off"
    left: float = 1.
    right: float = 1.
    start: float = 0.
    rate: float = 7.
    diameter: float = 2.3
    initial: float = .30
    spread: float = 1.
    gain: float = 1.
    drain: float = .08
    blink: float = -1.

    def __post_init__(self):
        if self.mode not in MODES: raise ValueError("涙の種類")
        for name,lo,hi in (("left",0,4),("right",0,4),("start",0,3600),("rate",0,100),
                           ("diameter",.5,4),("initial",0,1),("spread",0,3),
                           ("gain",0,4),("drain",0,2),("blink",-1,3600)):
            if not lo<=getattr(self,name)<=hi: raise ValueError(f"tear-{name} は {lo}〜{hi}")

    @classmethod
    def read(cls,args):
        return cls(args.tears,**{k:getattr(args,"tear_"+k) for k in cls.__annotations__ if k!="mode"})


class Pools:
    def __init__(self,opt):
        self.opt = opt
        self.factor = np.array([opt.left,opt.right],float)
        self.drop = np.pi/6*opt.diameter**3*.997
        self.capacity = self.drop+1.5
        self.volume = np.zeros(2)
        self.supplied = np.zeros(2)
        self.drained = np.zeros(2)
        self.passed = np.zeros(2)
        self.count = np.zeros(2,int)
        self.last = None
        self.shut = np.zeros(2)
        self.initialized = False

    def advance(self,time,blink,available):
        o = self.opt
        dt = 0. if self.last is None else max(0.,time-max(o.start,self.last))
        self.last = time
        close = np.clip(blink,0.,1.)
        rising = np.maximum(0.,close-self.shut)
        self.shut = close
        if time<o.start or o.mode=="off": return np.zeros(2)
        if not self.initialized:
            self.volume = self.capacity*o.initial*np.minimum(1.,self.factor)
            self.supplied += self.volume
            self.initialized = True
        active = (self.factor>0)&((self.count==0) if o.mode in ("single","blink") else True)
        q = self.factor*o.rate*(3. if o.mode=="sob" else 1.)*active
        # dV/dt = q-kV を積分。瞬きは閉じる区間だけ排出を加算。
        incoming = q*dt
        x = o.drain*dt
        after = self.volume*np.exp(-x)+incoming*(-np.expm1(-x)/x if x else 1.)
        after *= np.exp(-.075*rising)
        self.drained += self.volume+incoming-after
        self.supplied += incoming
        self.volume = after
        threshold = np.maximum(self.drop,self.capacity*(1.-.15*close))
        ready = (self.volume>=threshold) & active & available
        if o.mode=="well": ready[:] = False
        if o.mode=="blink": ready &= (close>=.55)&(rising>0)
        released = ready*self.drop
        self.passed += released
        self.count += ready
        self.volume -= released
        # こらえる表現や全枠使用中に、後からまとめて噴き出さない。
        excess = np.maximum(0.,self.volume-self.capacity)
        self.drained += excess
        self.volume -= excess
        return released

    def report(self):
        result = {}
        for i,side in enumerate(("left","right")):
            for k,a in (("pool_mg",self.volume),("input_mg",self.supplied),("drain_mg",self.drained),
                        ("sent_mg",self.passed),("drops",self.count),("blink",self.shut)):
                result["tear_"+side+"_"+k] = a[i].item()
        error = abs(self.supplied-self.drained-self.passed-self.volume).max()
        if error>1e-7: raise ArithmeticError("涙の収支")
        return dict(**result,tear_error_mg=error)


def lid_indices(part,eye,sg):
    visible = np.array([m.role=="skin" and m.visible for m in part.mats])
    t = part.T[visible[part.mat]]
    edge = t[:,[0,1,1,2,2,0]].reshape(-1,2)
    e,n = np.unique(np.sort(edge,axis=1),axis=0,return_counts=True)
    candidates = np.unique(e[n==1])
    x,y,z = part.V[candidates].T
    w = abs(eye[1])
    keep = (x>eye[0]-.33*w)&(sg*y>.64*w)&(sg*y<1.34*w)&(z<eye[2])&(z>eye[2]-.41*w)
    ids = candidates[keep]
    ids = ids[np.argsort(sg*part.V[ids,1])]
    if len(ids)<4: raise ValueError("下まぶたの境界を取得できない素体です")
    return ids


class Tears(Pools):
    def __init__(self,layer,opt):
        super().__init__(opt)
        part,d = layer.part,layer.drops
        eye = layer.s.base.landmarks["eye"]
        self.lids = [lid_indices(part,eye,sg) for sg in (1,-1)]
        head = np.flatnonzero(d.region==0)
        if len(head)<18: raise ValueError("涙を追跡する頭部の発生点が不足しています")
        self.slots = head[-16:].reshape(2,8)
        self.ids = self.slots.ravel()
        d.tears = self
        self.faces,self.weights,self.roots = [],[],[]
        self.hand = np.flatnonzero(np.isin(d.film.regions,(7,10)))
        self.hand_kg = 0.
        self.rest_height = part.V[d.tri,2].mean(1)
        self.chin = layer.s.base.landmarks["chin"][2]
        from ..core.geom import Tree
        a,b,c = part.V[d.tri].transpose(1,0,2)
        cheek = np.flatnonzero((d.film.regions==0)&(np.cross(b-a,c-a)[:,0]>0))
        tree = Tree(part.V,d.tri[cheek])
        for ids in self.lids:
            # 下縁の中央から外側へわずかにずらす。
            root = ids[np.argmin(abs(abs(part.V[ids,1])-abs(eye[1])*1.04))]
            self.roots.append(root)
            source = part.V[root]
            pt,index = tree.near((source+[.001,0.,-.0018])[None])
            if index[0]<0 or np.linalg.norm(pt[0]-source)>.009:
                raise ValueError("涙を受ける頬の面が見つかりません")
            tri = cheek[index[0]]
            self.faces.append(tri)
            w = bary(pt,part.V[d.tri[[tri]]])[0].clip(0)
            self.weights.append(w/w.sum())
        self.path = [[] for i in range(2)]
        self.falling = np.zeros(len(d.mass),bool)
        self.generation = np.zeros(len(d.mass),int)
        self.forward = np.array([0.,-1.,0.])
        self.prev_blink = np.zeros(2)

    def supply(self,d,time,blink,forward):
        self.forward = unit(forward)
        spare = (d.mass[self.slots]==0)&(d.free[self.slots]<=0)
        out = self.advance(time,blink,spare.any(1))
        for side in np.flatnonzero(out):
            j = self.slots[side,np.argmax(spare[side])]
            d.clear_interface([j])
            d.face[j],d.weights[j] = self.faces[side],self.weights[side]
            d.mass[j] = out[side]*1e-6
            d.film.incoming += d.mass[j]
            self.generation[j] = self.count[side]
            if self.forward[2]>=-.82:
                self.path[side].append((time,-1,None,self.generation[j],None))
            self.falling[j] = self.forward[2]<-.82

    def slip(self,d,volume,force,normal,props,speed):
        ids = self.ids
        # 既に濡れた筋上の滑りやすさ。通常の汗の保持力は変えない。
        law = replace(d.law,retention=max(.05,.22*d.law.retention))
        q = evaluate(volume[ids],force[ids],normal[ids],props[:,ids],law,0.,
                     quality="bake" if d.mode=="bake" else "live")
        speed[ids] = np.minimum(.14,q.speed*self.opt.spread)

    def detach(self,d,lift,normal):
        ids = self.ids
        # 下向きの目元、または顎下で肌の外向きに重力が働くとき。
        low = self.rest_height[d.face[ids]] < self.chin+.028
        lift[ids] = self.falling[ids] | (low & (normal[ids,2]<-.28))

    def wipe(self,d,skin,p,r,dt):
        ids = self.ids[(d.mass[self.ids]>0)&(d.free[self.ids]<=0)]
        if not len(ids) or not len(self.hand): return
        # 皮膚の手・指だけ。手袋は通常の布の接触処理に任せる。
        triangles = d.tri[self.hand]
        points = skin[triangles.ravel()]
        reach = np.maximum(r[ids],d.height[ids])
        if np.any(p[ids].max(0)+reach.max()<points.min(0)) or np.any(p[ids].min(0)-reach.max()>points.max(0)): return
        from ..core.geom import Tree
        q,index = Tree(skin,triangles).near(p[ids])
        fraction = np.clip(1.-np.linalg.norm(q-p[ids],axis=1)/np.maximum(reach,1e-12),0.,1.)
        take = d.mass[ids]*(-np.expm1(-dt*24*fraction))*(index>=0)
        np.add.at(d.film.kg,self.hand[index],take)
        d.mass[ids] -= take
        self.hand_kg += take.sum()

    def report(self):
        return dict(**super().report(),tear_wipe_mg=self.hand_kg*1.e6)

    def record(self,d,p,time):
        for k,slots in enumerate(self.slots):
            path = self.path[k]
            while path and time-path[0][0]>2.: path.pop(0)
            for j in slots[(d.mass[slots]>0)&(d.free[slots]<=0)]:
                gen = self.generation[j]
                prior = next((row[-1] for row in reversed(path) if row[3]==gen),None)
                if prior is None or np.linalg.norm(prior-p[j])>.00045:
                    path.append((time,d.face[j],d.weights[j].copy(),gen,p[j].copy()))
            del path[:-100]
