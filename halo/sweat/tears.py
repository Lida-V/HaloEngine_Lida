# Copyright (c) 2027 Lida
"""左右の下眼瞼に蓄えた余剰の涙を肌の滴へ受け渡す。量はmg、時間は秒。"""
from dataclasses import dataclass,replace
import numpy as np
from .surface import bary,unit
from ..wetting.contact import evaluate

MODES = ("off","well","single","blink","cry","sob")
EASING = ("physics","in","out","in-out","settle")


def travel(age,hold,duration,ease):
    """等速1のときの累積移動量。速度曲線を積分し、映像の刻みで差分を取る。"""
    t = np.maximum(age-hold,0.)
    if ease=="physics": return t
    x = np.minimum(t/duration,1.)
    tail = np.maximum(t-duration,0.)
    if ease=="in": return duration*x**3/3+tail
    if ease=="out": return duration*x*x*(1.-x/3)+tail
    if ease=="in-out": return duration*x**3*(1.-.5*x)+tail
    if ease=="settle": return duration*x*x*(3.-2*x)
    raise ValueError("涙の速度曲線")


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
    basal: float = 1.2
    evaporation: float = 1.
    patency_left: float = 1.
    patency_right: float = 1.
    pump: float = 1.
    wipe_strength: float = 1.
    wipe_time: float = 1.16
    wipe_profile: str = "standard"
    lipid_nm: float = 60.
    osmolarity: float = 300.
    permeability: float = 1.
    reflux: float = 0.
    pressure: float = 0.
    corner: float = 0.
    side: float = 0.
    hold: float = 0.
    ease: str = "physics"
    duration: float = .55

    def __post_init__(self):
        if self.mode not in MODES: raise ValueError("涙の種類")
        if self.ease not in EASING: raise ValueError("涙の速度曲線は "+", ".join(EASING))
        if not isinstance(self.wipe_profile,str) or not self.wipe_profile: raise ValueError("拭き取りの校正名")
        for name,lo,hi in (("basal",0,10),("evaporation",0,10),("pump",0,2),
                           ("patency_left",0,1),("patency_right",0,1),
                           ("lipid_nm",0,200),("osmolarity",100,600),("permeability",0,10),
                           ("reflux",0,1),("pressure",0,30),("corner",-1,1),("side",0,1),
                           ("hold",0,60),("duration",.01,60),
                           ("wipe_strength",0,10),("wipe_time",0,3600),
                           ("left",0,4),("right",0,4),("start",0,3600),("rate",0,100),
                           ("diameter",.5,4),("initial",0,1),("spread",0,3),
                           ("gain",0,4),("drain",0,2),("blink",-1,3600)):
            if not lo<=getattr(self,name)<=hi: raise ValueError(f"tear-{name} は {lo}〜{hi}")

    @classmethod
    def read(cls,args):
        return cls(args.tears,**{k:getattr(args,"tear_"+k) for k in cls.__annotations__ if k!="mode"})


class Pools:
    def __init__(self,opt,quality=None):
        from .ocular import Ocular
        self.ocular = Ocular(opt,quality) if quality else None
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
        elapsed = 0. if self.last is None else max(0.,time-self.last)
        self.last = time
        close = np.clip(blink,0.,1.)
        rising = np.maximum(0.,close-self.shut)
        self.shut = close
        if time<o.start or o.mode=="off":
            if self.ocular: self.ocular.step(elapsed,close,self.volume,np.zeros(2),0.)
            return np.zeros(2)
        if not self.initialized:
            self.volume = self.capacity*o.initial*np.minimum(1.,self.factor)
            self.supplied += self.volume
            self.initialized = True
        active = (self.factor>0)&((self.count==0) if o.mode in ("single","blink") else True)
        q = self.factor*o.rate*(3. if o.mode=="sob" else 1.)*active
        incoming = q*dt
        if self.ocular:
            self.ocular.step(elapsed,close,self.volume,incoming,dt)
            after = self.volume
            self.drained = self.ocular.transfer+self.ocular.withheld
        else:
            # 旧版の独立した溜まりの解析解。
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
        if self.ocular: self.ocular.withheld += excess
        self.drained += excess
        self.volume -= excess
        return released

    def report(self):
        result = self.ocular.report(self) if self.ocular else {}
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
        from .wipe import Wiper
        super().__init__(opt,"bake" if getattr(layer,"wetting","live")=="bake" else "live")
        self.wiper = Wiper(opt.wipe_strength,profile=opt.wipe_profile)
        part,d = layer.part,layer.drops
        eye = layer.s.base.landmarks["eye"]
        self.lids = [lid_indices(part,eye,sg) for sg in (1,-1)]
        head = np.flatnonzero(d.region==0)
        if len(head)<18: raise ValueError("涙を追跡する頭部の発生点が不足しています")
        self.slots = head[-16:].reshape(2,8)
        self.ids = self.slots.ravel()
        d.tears = self
        self.faces,self.weights,self.roots = [],[],[]
        self.anchors = []
        self.rest = part.V
        self.born = np.zeros(len(d.mass))
        self.right = np.array([1.,0.,0.])
        self.up = np.array([0.,0.,1.])
        self.steering = np.repeat([1.,-1.],self.slots.shape[1])
        self.motion = np.zeros((2,4))
        self.hand = np.flatnonzero(np.isin(d.film.regions,(7,10)))
        self.hand_kg = 0.
        self.rest_height = part.V[d.tri,2].mean(1)
        self.chin = layer.s.base.landmarks["chin"][2]
        from ..core.geom import Tree
        a,b,c = part.V[d.tri].transpose(1,0,2)
        cheek = np.flatnonzero((d.film.regions==0)&(np.cross(b-a,c-a)[:,0]>0))
        tree = Tree(part.V,d.tri[cheek])
        for ids in self.lids:
            # 従来の位置を0とし、実際の眼瞼縁の弧長に沿って目頭〜目尻へ移す。
            middle = np.argmin(abs(abs(part.V[ids,1])-abs(eye[1])*1.04))
            arc = np.r_[0.,np.linalg.norm(np.diff(part.V[ids],axis=0),axis=1).cumsum()]
            s = arc[middle]+abs(opt.corner)*(arc[-1 if opt.corner>=0 else 0]-arc[middle])
            i = np.clip(np.searchsorted(arc,s)-1,0,len(arc)-2)
            w = (s-arc[i])/max(1.e-12,arc[i+1]-arc[i])
            self.anchors.append((ids[i],ids[i+1],float(w)))
            self.roots.append(ids[i+int(w>.5)])
            source = self.root_point(len(self.anchors)-1,part.V)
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

    def root_point(self,k,v):
        i,j,w = self.anchors[k]
        return v[i]+w*(v[j]-v[i])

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
            self.born[j] = time
            if self.forward[2]>=-.82:
                self.path[side].append((time,-1,None,self.generation[j],None))
            self.falling[j] = self.forward[2]<-.82

    def slip(self,d,volume,force,normal,props,speed,tangent,dt):
        ids = self.ids
        # 既に濡れた筋上の滑りやすさ。通常の汗の保持力は変えない。
        law = replace(d.law,retention=max(.05,.22*d.law.retention))
        q = evaluate(volume[ids],force[ids],normal[ids],props[:,ids],law,0.,
                     quality="bake" if d.mode=="bake" else "live")
        o = self.opt
        rate = np.minimum(.14,q.speed*o.spread)
        age = self.last-self.born[ids]
        if o.hold or o.ease!="physics":
            end = travel(age,o.hold,o.duration,o.ease)
            start = travel(age-dt,o.hold,o.duration,o.ease)
            rate *= np.clip((end-start)/dt,0.,1.5)
        if o.side:
            # 引力と並べて、頭の局所下方向＋外向きを頬の接平面へ投影する。
            # 顎に近づくほど物理に戻す。左右で符号が反転する。
            n = normal[ids]
            aim = -self.up+.18*self.steering[:,None]*self.right
            along = aim-(aim*n).sum(1)[:,None]*n
            mix = o.side*np.clip((self.rest_height[d.face[ids]]-self.chin-.018)/.037,0.,1.)
            tangent[ids] = (1.-mix[:,None])*unit(tangent[ids])+mix[:,None]*unit(along)
        speed[ids] = rate
        for k,slots in enumerate(self.slots):
            self.motion[k] = 0.
            active = slots[(d.mass[slots]>0)&(d.free[slots]<=0)]
            if len(active):
                j = active[self.generation[active].argmax()]
                x = d.weights[j]@self.rest[d.tri[d.face[j]]]
                self.motion[k] = (self.last-self.born[j],speed[j]*1000,abs(x[1])*1000,x[2]*1000)

    def detach(self,d,lift,normal):
        ids = self.ids
        # 下向きの目元、または顎下で肌の外向きに重力が働くとき。
        low = self.rest_height[d.face[ids]] < self.chin+.028
        lift[ids] = self.falling[ids] | (low & (normal[ids,2]<-.28))

    def wipe(self,d,skin,p,r,dt):
        self.wiper.step(self,d,skin,p,r,dt)

    def report(self):
        info = dict(**super().report(),**self.wiper.report(),tear_wipe_mg=self.hand_kg*1.e6)
        for i,side in enumerate(("left","right")):
            for k,v in zip(("age_s","speed_mm_s","lateral_mm","height_mm"),self.motion[i]):
                info["tear_"+side+"_"+k] = float(v)
        return info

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
