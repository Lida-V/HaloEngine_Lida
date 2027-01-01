"""川を横断する道。河床、橋桁と欄干、歩く面を分ける。"""
import numpy as np
from .mesh import box,color,unit,ss
from .landform import bank,channel,level
from ..core.geom import Tree
from .vertical import down


def plan(p,g,raw):
    p.spans=[]
    if g.profile!="stream":return
    x,y=p.P.T
    river=getattr(g,"river",None)
    if river is None:
        side=x-channel(y,g.seed)[0]
        z=level("stream",y)
        crest=.53
    else:
        s,side,_=river.project(x,y)
        z=river.level(s)
        crest=river.cfg["height"]+.16 if river.sides else .53
    wet=bank(g,x,y)
    # 岸沿いの道と、同じ岸へ戻る水際の曲がりは橋にしない。
    edges=np.flatnonzero(np.diff(np.r_[False,wet<=0.,False]))
    for i,j in edges.reshape(-1,2):
        if i==0 or j==len(x) or side[i-1]*side[j]>=0:continue
        a,b=i-1,j
        left=bank(g,*(p.P+p.N*p.w*.5).T)
        right=bank(g,*(p.P-p.N*p.w*.5).T)
        margin=np.minimum.reduce((wet,left,right))
        while a>0 and margin[a]<.76:a-=1
        while b<len(x)-1 and margin[b]<.76:b+=1
        if p.spans and p.S[a]<=p.spans[-1][1]+.4:
            a=int(np.searchsorted(p.S,p.spans.pop()[0]))
        p.spans.append((p.S[a],p.S[b]))
    for start,end in p.spans:
        a,b=np.searchsorted(p.S,[start,end])
        high=max(z[a:b+1])+crest
        at=np.clip((p.S-start)/(end-start),0,1)
        span=np.maximum(high,np.maximum(raw[a],raw[b]))
        ramp=ss(0,3.5,np.maximum(start-p.S,p.S-end))
        top=span+.12*np.sin(np.pi*at)
        p.z[:]=ramp*p.z+(1-ramp)*top


def covered(p,s):
    mask=np.zeros_like(s,bool)
    for start,end in p.spans:mask|=(s>=start)&(s<=end)
    return mask


def build(world,g,p,m):
    rng=np.random.default_rng([p.it["seed"],1947])
    pad=.03 if p.kind=="stone" else -.02
    half=max(.54,p.w*.5)
    def xyz(s,u,h):
        d=np.asarray(s)
        def interp(v):return np.stack([np.interp(d,p.S,t) for t in v.T],axis=-1)
        q=interp(p.P)+unit(interp(p.N))*np.asarray(u)[...,None]
        return np.concatenate((q,(np.interp(d,p.S,p.z)+pad+h)[...,None]),axis=-1)
    def timber(a,b,u,w,bottom,h,c,mat="wood"):
        v,f=box((w,b-a,h),(u,(a+b)*.5,bottom+h*.5))
        v=xyz(v[:,1],v[:,0],v[:,2])
        m.add(v,f,mat,color(c)*rng.uniform(.82,1.09),ink=.3,orient=False)
        return v[4:]
    for start,end in p.spans:
        n=int(np.ceil((end-start)/.225))
        t=np.linspace(start,end,n+1)
        tops=[]
        for a,b in zip(t,t[1:]):
            tops.append(timber(a,b,0,2*half,-.11,.11,"#986944"))
            for side in (-1,1):
                timber(a+.009,b-.009,side*(half-.08),.12,0,.094,"#5c3a26")
        v=np.vstack(tops)
        tri=(np.arange(n)[:,None,None]*4+np.array([[0,1,3],[0,3,2]])).reshape(-1,3)
        g.walk.append(Deck(v,tri))
        posts=np.linspace(start,end,max(3,int(np.ceil((end-start)/1.32))+1))
        for side in (-1,1):
            u=side*(half-.08)
            for s in posts:
                timber(s-.065,s+.065,u,.13,0,1.02,"#65412a")
                timber(s-.08,s+.08,u,.16,1.02,.038,"#393634")
            for a,b in zip(posts,posts[1:]):
                timber(a,b,.78*u,.18,-.34,.24,"#492f20")
                for dz in (.48,.91):timber(a,b,u,.10,dz,.084,"#825337")
            for point in xyz(t,u,0):
                world.space.add(*point[:2],.08,"bridge")
        for s in (start,end):
            timber(s-.17,s+.17,0,2*half+.12,-.76,.63,"#756e60","stone")
        world.bridges.append(dict(start=float(start),end=float(end),width=2*half,
                                  center=xyz(.5*(start+end),0,0).tolist()))


class Deck:
    def __init__(self,v,t):
        self.tree=Tree(v,t)
        self.lo,self.hi=v[:,:2].min(0),v[:,:2].max(0)

    def __call__(self,x,y):
        x,y=np.asarray(x),np.asarray(y)
        if x.shape!=y.shape:x,y=np.broadcast_arrays(x,y)
        if x.ndim==0 and (x<self.lo[0] or y<self.lo[1] or x>self.hi[0] or y>self.hi[1]):
            return np.array(-np.inf)
        inside=(x>=self.lo[0])&(y>=self.lo[1])&(x<=self.hi[0])&(y<=self.hi[1])
        if inside.all():
            d,i=down(self.tree,x,y)
            return np.where(i>=0,1000.-d,-np.inf).reshape(x.shape)
        z=np.full(x.shape,-np.inf)
        if inside.any():
            d,i=down(self.tree,x[inside],y[inside])
            z[inside]=np.where(i>=0,1000.-d,-np.inf)
        return z



def clearance(w):
    """橋付近では樹冠用の配置円を幹に絞り、床板より低い静止岩の円を外す。"""
    parts={p.name:p for p in w.parts}
    space=w.space
    keep=np.ones(len(space.c),bool)
    targets=[o for o in w.objects if not o.get("keys") and o["type"] in ("tree","pine","rock","cherry")]
    if not targets:return
    xy=np.array([[o['x'],o['y']] for o in targets])
    z=w.height(*xy.T)
    bed=w.ground.surface(*xy.T)
    close=np.zeros(len(xy),bool)
    for p in w.paths:
        for a,b in p.spans:
            d,i=p.kd.query(xy)
            close|=(d<p.w/2+4)&(p.S[i]>=a-4)&(p.S[i]<=b+4)
    for i in np.flatnonzero(close):
        o=targets[i]
        c=np.flatnonzero((space.c[:,:2]==xy[i]).all(1)&(np.asarray(space.who)==o["type"]))
        if len(c)!=1 or not o["spans"]:continue
        v=np.vstack([parts[n].V[a:b] for n,a,b in o["spans"]])
        if o["type"]=="rock":
            if z[i]>bed[i]+.12 and v[:,2].max()<z[i]-.10:keep[c]=False
        else:
            trunk=v[v[:,2]<o['z']+1.8,:2]
            if len(trunk):space.c[c,2]=min(space.c[c[0],2],np.linalg.norm(trunk-xy[i],axis=1).max())
    if not keep.all():
        idx=np.r_[0,keep.cumsum()]
        for o in w.objects:
            if "circle_span" in o:o["circle_span"]=tuple(int(idx[k]) for k in o["circle_span"])
        space.c=space.c[keep]
        space.who=[name for name,k in zip(space.who,keep) if k]
