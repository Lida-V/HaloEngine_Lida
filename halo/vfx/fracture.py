# Copyright (c) 2026 Lida
"""破壊用の組積造。接合強さは部材1個を切り離す力積 N·s。"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import fields

HZ = 120
BUILDING = dict(at=[0,1.16,0],columns=8,rows=7,returns=3,brick=[.56,.31,.35],door=2)
VAULT = dict(at=[0,-.54,0],opening=[2.4,1.94,.18],room=[4.2,3.8,2.6],columns=5,rows=4)
HIT = dict(t=.65,at=[0,.55,.52],radius=2.35,impulse=750)
DEFAULT = dict(density=1350.,strength=142.,friction=.63,bounce=.18,seed=57,duration=6.)


def design(data, *, release_only=False):
    fields(data,dict(density=(100,8000),strength=(.1,50000),friction=(0,2),bounce=(0,.85),
                     seed=(0,2**32-1),duration=(.1,30)),
           ["building","vault","blocks","hits"],"demolition")
    d = DEFAULT | data
    if not any(k in d for k in ("building","vault","blocks")):
        d.update(building={},vault={})
    for key,default in (("building",BUILDING),("vault",VAULT)):
        if key not in d: continue
        extra = (dict(returns=(0,5),door=(0,4),brick=3) if key=="building"
                 else dict(opening=3,room=3))
        fields(d[key],dict(at=3,columns=(2,12),rows=(2,12)) | extra, [],key)
        s = d[key] = default | d[key]
        if any(type(s[k]) is not int for k in ("columns","rows","returns","door") if k in s):
            raise ValueError("列・段・側壁・扉の数は整数")
        if key=="building":
            if min(s["brick"])<.13 or max(s["brick"])>1.5 or s["door"]>=s["columns"]:
                raise ValueError("建物の部材と開口幅を確認してください")
        else:
            a,b,h=s["opening"]
            w,l,z=s["room"]
            if (not .12<=h<=.5 or not 1.2<=z<=12 or min(a/s["columns"],b/s["rows"])<.15
                    or max(w,l)>20 or w<a+.2 or l<b+.2 or s["at"][2]!=0):
                raise ValueError("地下室は開口より各辺0.2m以上広くし、atのZは0にしてください")
    blocks = d.get("blocks",[])
    limit=1024 if release_only else 240
    if not isinstance(blocks,list) or len(blocks)>limit:
        raise ValueError(f"blocks は部材の配列（{limit}個まで）")
    for b in blocks:
        fields(b,dict(at=3,size=3,strength=(.1,50000)),[],"block")
        if not {"at","size"}<=b.keys() or min(b["size"])<.1 or max(b["size"])>8:
            raise ValueError("block に中心 at と寸法 size が必要です")
    if not blocks and "building" not in d and "vault" not in d:
        raise ValueError("破壊する部材がありません")
    hits = d.get("hits",[HIT])
    if not isinstance(hits,list) or len(hits)>32: raise ValueError("hits は32回まで")
    for h in hits:
        fields(h,dict(t=(0,d["duration"]),at=3,radius=(.01,100),impulse=(0,50000)),[],"hit")
    d["hits"] = [HIT|h for h in hits]
    if any(round(h["t"]*HZ)>=round(d["duration"]*HZ) for h in d["hits"]):
        raise ValueError("各衝撃の時刻は破砕計算の終了より前にしてください")
    return d


@lru_cache(maxsize=1)
def library():
    from ..core.native import load
    dll = load("rubble")
    dll.hr_rubble.argtypes = [ct.c_void_p,ct.c_int,ct.c_double,ct.c_double]
    dll.hr_rubble.restype = ct.c_int
    return dll


def tick(state,bounce,friction):
    if (state.dtype!=np.float64 or state.ndim!=2 or state.shape[1]!=27 or
            not state.flags.c_contiguous or not state.flags.writeable):
        raise ValueError("破片の状態は連続した倍精度27列")
    n=library().hr_rubble(state.ctypes.data,len(state),bounce,friction)
    if not n: raise RuntimeError("破片の剛体更新に失敗")
    return n


def masonry(q):
    # 交互に半個ずつ目地をずらす。扉の上のまぐさ、天端、両側の戻り壁も独立した部材。
    center=np.array(q["at"],float)
    w,l,h=q["brick"]
    n,r,k=q["columns"],q["rows"],q["returns"]
    door=q["door"]
    span=n*w
    for row in range(r):
        z=(row+.5)*h
        gap=door*w if row<r-2 else 0
        runs=[(-span/2,-gap/2),(gap/2,span/2)] if gap else [(-span/2,span/2)]
        for a,b in runs:
            edges=np.arange(a+w*(.5 if row%2 else 1),b-.26*w,w)
            for i,j in zip([a,*edges],[*edges,b]):
                yield center+[(i+j)/2,0,z],[j-i,l,h],"stone" if row!=r-2 else "trim"
        for side in (-1,1):
            for j in range(k):
                yield center+[side*(span-l)/2,l/2+w*(j+.5),z],[l,w,h],"stone"
    for i in range(n):
        yield center+[(i-(n-1)/2)*w,k*w/2,r*h+.095],[w,l+k*w+.16,.19],"cap"


def panels(q):
    a,b,h=q["opening"]
    n,m=q["columns"],q["rows"]
    for i in range(n):
        for j in range(m):
            yield (np.array(q["at"])+[a*((i+.5)/n-.5),b*((j+.5)/m-.5),-h/2],
                   [a/n,b/m,h],"tile")


def surround(cx,cy,z,w,l,h,a,b):
    for s in (-1,1):
        yield [cx+s*(w+a)/4,cy,z],[(w-a)/2,l,h]
        yield [cx,cy+s*(l+b)/4,z],[a,(l-b)/2,h]


def boundaries(vault):
    # 物理用の地表と地下の天井は同じ4分割。壁は天井から床までをふさぐ。
    if not vault:
        yield [0,0,-.5],[400,400,1]
        return
    x,y,_=vault["at"]
    a,b,h=vault["opening"]
    w,l,z=vault["room"]
    yield from surround(x,y,-h/2,400,400,h,a,b)
    yield [x,y,-z-.3],[400,400,.6]
    yield from surround(x,y,-(z+h)/2,400,400,z-h,w,l)


class Structure:
    def __init__(self,raw,*,release_only=False):
        # 大量の部材は接合・初速の決定だけを担当し、専用のtickへは渡さない。
        self.release_only=release_only
        self.q=q=design(raw,release_only=release_only)
        pieces=[]
        if "building" in q: pieces.extend(masonry(q["building"]))
        if "vault" in q: pieces.extend(panels(q["vault"]))
        fixed=len(pieces)
        pieces.extend((b["at"],b["size"],"stone") for b in q.get("blocks",[]))
        self.n=n=len(pieces)
        limit=1024 if release_only else 320
        if n>limit: raise ValueError(f"1棟の可動部材は合わせて{limit}個まで")
        self.kinds=np.array([p[2] for p in pieces])
        walls=list(boundaries(q.get("vault")))
        self.initial=a=np.zeros((n+len(walls),27))
        for i,(at,size,*_) in enumerate(pieces+walls):
            a[i,:3]=at
            a[i,9:18]=np.eye(3).ravel()
            a[i,18:21]=np.array(size)*.5
        self.mass=8*a[:n,18:21].prod(1)*q["density"]
        self.strength=np.full(n,float(q["strength"]))
        for i,b in enumerate(q.get("blocks",[])):
            self.strength[fixed+i]=b.get("strength",q["strength"])
        # 接触する面を調べる。点や辺だけで支え合う配置は接合しない。
        gap=abs(a[:n,None,:3]-a[None,:,:3])-a[:n,None,18:21]-a[None,:,18:21]
        if np.any(np.triu((gap[:,:n].max(2)<-1e-6),1)) or np.any(gap[:,n:].max(2)<-1e-6):
            raise ValueError("破壊前の部材が他の部材または地面と重なっています")
        bonds=(gap.max(2)<1e-5)&((gap<-.001).sum(2)==2)
        self.links=bonds[:,:n]
        self.roots=bonds[:,n:].any(1)
        self.hits={}
        for hit in q["hits"]:
            self.hits.setdefault(round(hit["t"]*HZ),[]).append(hit)
        self.eccentric=np.random.default_rng(q["seed"]).uniform(-.36,.36,(n,3))*a[:n,18:21]
        self.reset()

    def reset(self):
        self.a=self.initial.copy()
        self.broken=np.zeros(self.n,bool)
        self.damage=np.zeros(self.n)
        self.frame=self.contacts=self.secondary=self.unsupported=self.substeps=0
        self._release(np.zeros(self.n,bool))

    def _release(self,cut):
        alive=~(self.broken|cut)
        stable=self.roots & alive
        while True:
            more=alive & ~stable & self.links[stable].any(axis=0)
            if not more.any(): break
            stable |= more
        detached=alive & ~stable
        self.unsupported+=int(detached.sum())
        self.broken |= cut | detached
        self.a[:self.n,21]=self.broken/self.mass

    def hit(self,event):
        body=self.a[:self.n]
        delta=body[:,:3]-event["at"]
        dist=np.linalg.norm(delta,axis=1)
        load=event["impulse"]*np.maximum(0,1-dist/event["radius"])**1.5
        self.damage+=load/self.strength
        self._release(self.damage>=1)
        delta[:,2]+=.12
        delta[~delta.any(1),2]=1.
        direction=delta/np.linalg.norm(delta,axis=1,keepdims=True)
        impulse=direction*np.minimum(load,22*self.mass)[:,None]*self.broken[:,None]
        body[:,3:6]+=impulse/self.mass[:,None]
        R=body[:,9:18].reshape(-1,3,3)
        local=np.einsum("nij,nj->ni",R,impulse)
        h2=body[:,18:21]**2
        inertia=self.mass[:,None]*(h2.sum(1,keepdims=True)-h2)/3
        torque=np.cross(self.eccentric,local)/inertia
        body[:,6:9]+=np.einsum("nji,nj->ni",R,torque)

    def advance(self):
        if self.release_only:raise RuntimeError("破断専用の構造物はRapierで進めてください")
        for hit in self.hits.get(self.frame,()): self.hit(hit)
        if self.broken.any():
            self.substeps+=tick(self.a,self.q["bounce"],self.q["friction"])
            self.contacts+=int(self.a[:,26].sum()/2)
            # 残った壁に衝突で伝わった力積。静荷重で接合が疲労し続けないよう下限を設ける。
            b=self.a[:self.n]
            loads=np.maximum(0,b[:,22]-.18*self.strength)
            self.damage[~self.broken]+=(loads/self.strength)[~self.broken]
            cut=(self.damage>=1)&~self.broken
            if cut.any():
                self.secondary+=int(cut.sum())
                self._release(cut)
                b[cut,3:6]=b[cut,23:26]/self.mass[cut,None]
        self.frame+=1

    def seek(self,t):
        goal=round(HZ*max(0,min(t,self.q["duration"])))
        if goal<self.frame: self.reset()
        while self.frame<goal: self.advance()
        return self.a[:self.n]


def inspect_project(path,requests,live=False):
    """作品を上書きせずに同じ設定を実時間窓または数値比較へ渡す。"""
    import json
    from .catalog import parse
    from . import cues
    raw=json.loads(path.read_text(encoding="utf-8-sig"))
    items=cues(raw.get("vfx",[]))
    events=[q for q in items if "demolition" in q]
    if len(events)!=1 or any("crater" in q for q in items):
        raise ValueError("作品の vfx に demolition を1件指定してください")
    q=events[0]
    params=design(q["demolition"])
    changes=[]
    for request in requests:
        label,value,scale=parse(request)
        label={"強度":"strength","反発":"bounce","密度":"density","摩擦":"friction",
               "初撃":"hits.0.impulse"}.get(label,label)
        target=params
        *parts,key=label.split(".")
        for part in parts:
            if isinstance(target,dict) and part in target:
                target=target[part]
            elif isinstance(target,list) and part.isdecimal() and int(part)<len(target):
                target=target[int(part)]
            else:
                raise ValueError(f"破壊の調整先を確認してください {label}")
        if not isinstance(target,dict) or key not in target:
            raise ValueError(f"破壊の調整先を確認してください {label}")
        old=target[key]
        if scale:
            if type(old) not in (int,float): raise ValueError(f"{label} は倍率指定できません")
            value*=old
            if type(old) is int and value.is_integer(): value=int(value)
        target[key]=value
        changes.append(dict(field=label,before=old,after=value))
    q["demolition"]=design(params)
    if live:
        from .preview import ruins
        return ruins(path,raw=raw) | dict(changes=changes)
    s=Structure(q["demolition"])
    samples=[]
    for t in sorted({0.,s.q["duration"],*[min(s.q["duration"],h["t"]+.25) for h in s.q["hits"]]}):
        state=s.seek(t)
        entry=dict(seconds=t,broken=int(s.broken.sum()),secondary=s.secondary,unsupported=s.unsupported)
        if "vault" in s.q:
            depth=s.q["vault"]["opening"][2]
            below=state[:,2]<-depth
            entry.update(below=int(below.sum()),building_below=int((below&(s.kinds!="tile")).sum()))
        samples.append(entry)
    return dict(parts=s.n,changes=changes,demolition=s.q,samples=samples)
