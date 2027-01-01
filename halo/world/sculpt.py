"""地面の筆跡。1ストロークにつき最も近い点の強度を1回だけ加える。"""
import numpy as np
from scipy.spatial import cKDTree
from ..spec import SpecError


def check(rows):
    if not isinstance(rows,list) or len(rows)>256:
        raise SpecError("world.brushes は256本までの配列です")
    def number(v,a,b):return type(v) in (float,int) and a<=v<=b
    total=0
    for i,r in enumerate(rows):
        tag=f"world.brushes[{i}]"
        if not isinstance(r,dict) or set(r)!={"points","radius","mode","value"}:
            raise SpecError(tag+" は points・radius・mode・value で指定してください")
        p=r["points"]
        if not isinstance(p,list) or not 1<=len(p)<=512 or not all(
            isinstance(a,(tuple,list)) and len(a)==2 and all(number(x,-600,600) for x in a) for a in p):
            raise SpecError(tag+" の [x,y] は±600 mで1〜512点です")
        if r["mode"] not in ("lift","level") or not number(r["radius"],.25,30):
            raise SpecError(tag+" は lift または level、半径0.25〜30 mです")
        cap=12 if r["mode"]=="lift" else 600
        if not number(r["value"],-cap,cap):raise SpecError(tag+f" の値は±{cap} m以内です")
        length=np.linalg.norm(np.diff(np.asarray(p,float),axis=0),axis=1).sum()
        if length>400:raise SpecError(tag+" が400 mを超えました。筆跡を分けてください")
        total+=length/r["radius"]+1
    if total>5000:raise SpecError("筆跡が細かすぎます。半径を大きくしてください")
    return rows


class Stroke:
    def __init__(self,r):
        self.r=r["radius"]
        self.value=r["value"]
        self.level=r["mode"]=="level"
        p=np.asarray(r["points"],float)
        parts=[p[:1]]
        for a,b in zip(p,p[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)*12/self.r)))
            parts.append(np.linspace(a,b,n+1)[1:])
        self.p=np.vstack(parts)
        self.tree=cKDTree(self.p)
        self.lo,self.hi=p.min(0)-self.r,p.max(0)+self.r

    def apply(self,x,y,h):
        x,y,h=np.broadcast_arrays(x,y,h)
        ok=(x>=self.lo[0])&(x<=self.hi[0])&(y>=self.lo[1])&(y<=self.hi[1])
        if not ok.any():return h
        z=h.astype(float,copy=True)
        d=self.tree.query(np.column_stack((x[ok],y[ok])),distance_upper_bound=self.r)[0]
        weight=np.maximum(0,1-(d/self.r)**2)**2
        z[ok]+=weight*(self.value-z[ok] if self.level else self.value)
        return z

    def detail(self):
        # 短い筆でも頂点間に埋もれないよう筆の周囲に格子を足す。
        d=self.r/5
        q=np.arange(-5,6)
        a,b=np.meshgrid(q,q)
        disk=np.c_[a.ravel(),b.ravel()]
        cells=np.rint(self.p[::2]/d).astype(int)
        cells=np.unique(cells,axis=0)
        pts=cells[:,None]+disk[(disk**2).sum(1)<=26]
        return np.unique(pts.reshape(-1,2),axis=0)*d,.72*d

