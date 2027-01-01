"""EI06〜08 粒子層の連鎖、面放出、力場。位置はm、時刻は整数刻み。"""
from zlib import crc32
import numpy as np
from ..integration.events import check_children
from . import fields,number
from .shape import KEYS as SHAPES

KEYS = ("skin","children","surface","field","petal","sequence","stream","spiral","turbulence","motion","tint",*SHAPES)


def sample_surface(vertices, faces, n, rng):
    v=np.asarray(vertices,float)
    f=np.asarray(faces)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
        f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu" or
        not len(f) or f.min()<0 or f.max()>=len(v)):
        raise ValueError("surfaceの頂点または三角面が不正です")
    a,b,c=v[f].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    if not np.isfinite(area.sum()) or area.sum()<=0:
        raise ValueError("surfaceに面積のある三角形が必要です")
    ids=rng.choice(len(area),size=n,p=area/area.sum())
    s,t=rng.random((2,n))
    s=np.sqrt(s)
    weights=np.stack([1-s,s*(1-t),s*t],1)
    return ids,weights


def positions(surface,ids,weights,t):
    v=np.asarray(surface["vertices"],float)
    if "end" in surface:
        alpha=np.clip(np.asarray(t)/surface["seconds"],0,1)
        target=np.asarray(surface["end"],float)
        v0=v[np.asarray(surface["faces"])[ids]]
        v1=target[np.asarray(surface["faces"])[ids]]
        tri=v0+(v1-v0)*alpha[...,None,None]
    else:
        tri=v[np.asarray(surface["faces"])[ids]]
    return np.einsum("ijk,ij->ik",tri,weights)


def check(d):
    from .material import SHEETS, SPRITES
    if d.get("particle_backend")=="cuda":
        raise ValueError("子粒子・面放出・力場・流れ・乱れ・放出の形はparticle_backend=cpuを指定")
    particles={q["name"]:q for q in d["layers"] if q["type"]=="particles"}
    graph={}
    targets=set()
    for name,q in particles.items():
        rules=q.get("children",[])
        if not isinstance(rules,list) or len(rules)>32:
            raise ValueError(f"{name}.children は32件以下の配列")
        graph[name]=[]
        for rule in rules:
            fields(rule,dict(count=(1,4096),probability=(0,1)),["on","layer"],name)
            if rule.get("on") not in ("birth","floor","death") or not isinstance(rule.get("layer"),str):
                raise ValueError(f"{name}: onはbirth/floor/death、layerは子の名前")
            if rule["on"]=="floor" and "floor" not in q:
                raise ValueError(f"{name}: floorが必要です")
            graph[name].append(rule["layer"])
            targets.add(rule["layer"])
        if "skin" in q:
            from .skin import check as skin_check
            skin_check(q["skin"],name+".skin")
            if q["skin"].get("order")=="front":
                from .body import leads
                have=[x["name"] for x in d["layers"] if leads(x)]
                if q["skin"]["layer"] not in have:
                    raise ValueError(f"{name}.skin.layer {q['skin']['layer']!r} に合わせられません。melt・ignite・走査の lines を持つ体の層を選んでください："+(" / ".join(have) or "ありません"))
        if "surface" in q:
            surface=q["surface"]
            fields(surface,dict(seconds=(.001,120)),["vertices","faces","end","follow"],name)
            if not {"vertices","faces"}<=surface.keys() or type(surface.get("follow",False))!=bool:
                raise ValueError("surfaceはverticesとfacesが必要です")
            sample_surface(surface["vertices"],surface["faces"],0,np.random.default_rng(0))
            if "end" in surface:
                end=np.asarray(surface["end"],float)
                if "seconds" not in surface or end.shape!=np.shape(surface["vertices"]) or not np.isfinite(end).all():
                    raise ValueError("変形後の頂点と秒数を確認してください")
        if "field" in q:
            fields(q["field"],dict(center=3,pull=(-1000,1000),vortex=(-1000,1000)),[],name)
        if "spiral" in q:
            from .figure import check as spiral
            spiral(q,name)
        from .drift import check as drift
        drift(q,name)
        from .shape import check as shape
        shape(q,name)
        from .motion import check as motion
        motion(q,name)
        if "petal" in q:
            if type(q["petal"])!=bool or "material" in q:
                raise ValueError("立体花びらにはmaterialを併用できません")
        if "sequence" in q:
            seq=q["sequence"]
            if not isinstance(seq,list) or not 1<=len(seq)<=32 or "material" not in q or any(k not in SPRITES or k in SHEETS for k in seq):
                raise ValueError("sequenceはmaterialと1〜32枚の粒子模様を指定")
    depth={k:0 for k in graph}
    for name in check_children(graph):
        if name in targets and any(k in particles[name] for k in ("surface","emit","keys","bursts")):      # start は、描き始める時刻としてだけ効く
            raise ValueError(f"{name}: 子の時刻と場所は親が決めます")
        for target in graph[name]:
            depth[target]=max(depth[target],depth[name]+1)
            if depth[target]>4:
                raise ValueError(f"{name} → {target}: 子粒子は4世代まで")


class Cascade:
    def __init__(self,sim):
        self.clouds={c.q["name"]:c for c in sim.clouds.values()}
        self.seed=sim.design["seed"]
        self.log=[]
        self.suppressed=0
        self.used={}
        for q in sim.design["layers"]:
            for rule in q.get("children",[]):
                name=rule["layer"]
                if name in self.clouds:
                    self.clouds[name].birth.fill(2**40)
                    self.used[name]=0
        self.births(0)

    def births(self,tick):
        # 親と子が同じ刻みに生まれても各粒子が発火するのは一度。
        for name,c in sorted(self.clouds.items()):
            if name not in self.used and c.q.get("children"):
                for i in np.flatnonzero(c.birth==tick):
                    self.fire(c,int(i),"birth",tick)

    def fire(self,c,i,trigger,tick):
        from .sim import Particles
        for k,rule in enumerate(c.q.get("children",[])):
            name=rule["layer"]
            if rule["on"]!=trigger or name not in self.used:
                continue
            child=self.clouds[name]
            token=crc32((c.q["name"]+"/"+name+"/"+trigger).encode())
            seed=[self.seed,token,c.q.get("seed",0),child.q.get("seed",0),i,k]
            if np.random.default_rng(seed).random()>=rule.get("probability",1):
                continue
            start=self.used[name]
            count=rule.get("count",1)
            n=min(count,len(child.p)-start)
            self.used[name]+=n
            self.suppressed+=count-n
            self.log.append(dict(tick=tick,source=c.q["name"],parent=i,layer=name,
                                 trigger=trigger,count=n,suppressed=count-n))
            if not n:
                continue
            new=Particles(dict(child.q,count=n),seed+[1])
            slot=slice(start,start+n)
            child.birth[slot]=tick
            child.p[slot]=new.p+c.p[i]
            if "floor" in child.q:
                child.p[slot,2]=np.maximum(child.p[slot,2],child.q["floor"])
            for attr in ("lifetime","width","v","stars",*(("head",) if hasattr(child,"head") else ())):
                getattr(child,attr)[slot]=getattr(new,attr)
            child.v[slot]+=c.v[i]*child.q.get("motion",{}).get("inherit",0)
            for h in child.history:
                h[slot]=child.p[slot]
            for j in range(start,start+n):
                self.fire(child,j,"birth",tick)

    def finish(self,tick):
        for name,c in sorted(self.clouds.items()):
            if c.q.get("children"):
                for i in c.first_hits:
                    self.fire(c,int(i),"floor",tick)
                for i in np.flatnonzero(c.birth+c.lifetime==tick):
                    self.fire(c,int(i),"death",tick)
        self.births(tick)


def petal_faces(cloud,tick):
    """1粒に折り目のある花びらを4三角。CPUとD3Dで同じ頂点。"""
    u=(tick-cloud.birth)/cloud.lifetime
    ids=np.flatnonzero((u>=0)&(u<1))
    a=u[ids]*5+ids
    x,y,z=np.array([[0,-1.6,0],[.85,-.1,.24],[.68,1.1,.4],[0,1.45,.2],
                    [-.68,1.1,.4],[-.85,-.1,.24]]).T[:,None,:]
    c,s=np.cos(a[:,None]),np.sin(a[:,None])
    h=x*c-z*s
    rot=np.stack((h*c-y*s,h*s+y*c,x*s+z*c),2)
    v=cloud.p[ids,None,:]+rot*cloud.width[ids,None,None]*(1-u[ids,None,None]**2)
    return v[:,[[0,1,3],[1,2,3],[0,3,5],[3,4,5]]].reshape(-1,3,3)
