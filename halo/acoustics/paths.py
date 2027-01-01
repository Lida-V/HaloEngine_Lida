"""有限の箱面の鏡像法、回り道のフレネル回折、シーンの可動部の光線検査。"""
import math
from functools import lru_cache
import numpy as np
from scipy.special import fresnel
from ..sound import SR
from ..world import tracks


def at(wall,t):
    delta=np.asarray(wall.get("velocity",[0,0,0]))*t
    return dict(wall,min=wall["min"]+delta,max=wall["max"]+delta)


def ray(tree,start,end):
    delta=end-start
    length=np.linalg.norm(delta)
    if length<=.04: return False
    u=delta/length
    return bool(np.isfinite(tree.ray(start+.02*u,u,length-.04)[0]))


def blocks(space,start,end,t):
    if space.tree is not None and ray(space.tree,start,end): return True
    for obj,tree in space.moving:
        ref=tracks.rest(obj)
        pose=tracks.sample(obj,t)
        if pose[4]<=0: continue
        R=tracks.rotz(pose[3]-ref[3])*(ref[4]/pose[4])
        if ray(tree,(start-pose[:3])@R,(end-pose[:3])@R): return True
    return False


def mirrors(a,b,wall):
    # 鏡像と耳を結ぶ線分が実際の面の内側を通る場合だけ残す。
    for i in range(3):
        for sign,plane in ((-1,wall["min"][i]),(1,wall["max"][i])):
            if min(sign*(a[i]-plane),sign*(b[i]-plane))<=1e-6: continue
            image=b.copy()
            image[i]=2*plane-b[i]
            q=a+(image-a)*((plane-a[i])/(image[i]-a[i]))
            if np.all(q>=wall["min"]-1.e-7) and np.all(q<=wall["max"]+1.e-7):
                yield q,float(np.linalg.norm(image-a))


def around(a,b,wall,count=1):
    # 遮蔽物の各面へ回り込む最短の折れ線を、可視な2辺上で展開する。
    from .space import crosses
    lo,hi=wall["min"],wall["max"]
    best=None
    candidates=[]
    if np.any([np.all((p>=lo)&(p<=hi)) for p in (a,b)]): return None
    for i in range(3):
        for j in range(3):
            if i==j: continue
            k=3-i-j
            for side in (lo[j]-1.e-5,hi[j]+1.e-5):
                p,q=np.zeros(3),np.zeros(3)
                p[j]=q[j]=side
                p[i]=min(hi[i],max(lo[i],a[i]))
                q[i]=min(hi[i],max(lo[i],b[i]))
                u=math.hypot(p[i]-a[i],side-a[j])
                v=math.hypot(q[i]-b[i],side-b[j])
                total=u+v+abs(q[i]-p[i])
                if total<1e-8: continue
                if count==1 and best is not None and math.hypot(total,b[k]-a[k])>=best[0]: continue
                slope=(b[k]-a[k])/total
                p[k]=min(hi[k],max(lo[k],a[k]+slope*u))
                q[k]=min(hi[k],max(lo[k],b[k]-slope*v))
                if crosses(a,p,wall) or crosses(q,b,wall): continue
                length=np.linalg.norm(a-p)+np.linalg.norm(p-q)+np.linalg.norm(b-q)
                if count>1 and not any(np.allclose(p,x) and np.allclose(q,y) for _,x,y in candidates):
                    candidates.append((length,p,q))
                if best is None or length<best[0]: best=(length,p,q)
    if count>1: return sorted(candidates,key=lambda c:c[0])[:count]
    return best


def diffraction(extra):
    # 半平面のフレネル積分。時間差は経路長から別に付ける。
    freqs=np.fft.rfftfreq(128,1/SR)
    s,c=fresnel(np.sqrt(4.*extra*freqs/343.))
    amplitude=np.hypot(.5-c,.5-s)/np.sqrt(2.)
    return np.roll(np.fft.irfft(amplitude),64)*np.hanning(128)


@lru_cache(maxsize=128)
def absorption(bands):
    gain=np.sqrt(1-np.array(bands))
    if gain[0]==gain[1]==gain[2]: return gain[:1],0
    f=np.fft.rfftfreq(129,1/SR)
    curve=np.interp(f,[300,2000,8000],gain)
    return np.roll(np.fft.irfft(curve,129),64)*np.hanning(129),64


def visible_faces(p,walls):
    for w in walls:
        if not w["reflection"]: continue
        for i in range(3):
            if p[i]<w["min"][i]: yield w,i,w["min"][i],-1
            if p[i]>w["max"][i]: yield w,i,w["max"][i],1


def double(ear,src,walls):
    # 把握しやすいように耳と音源をそれぞれ一度鏡映し、2面上の交点を順にたどる。
    for a,i,u,s in visible_faces(ear,walls):
        x=ear.copy()
        x[i]=2*u-ear[i]
        for b,j,v,r in visible_faces(src,walls):
            if a is b: continue
            y=src.copy()
            y[j]=2*v-src[j]
            d=y-x
            if abs(d[i])<1e-9 or abs(d[j])<1e-9: continue
            m,n=(u-x[i])/d[i],(v-x[j])/d[j]
            if not 0<m<n<1: continue
            p,q=x+m*d,x+n*d
            if s*(q[i]-u)<=1e-7 or r*(p[j]-v)<=1e-7: continue
            if any(np.any(z<w["min"]-1e-7) or np.any(z>w["max"]+1e-7) for z,w in ((p,a),(q,b))): continue
            yield a,b,p,q,float(np.linalg.norm(d))


def mesh_edge(space,ear,src,t):
    # 直達線に当たる面の辺だけを候補にする。内部の対角線は近接する同一平面を除外。
    trees=[]
    if space.tree is not None: trees.append((space.tree,np.zeros(3),np.eye(3)))
    for obj,tree in space.moving:
        pose,ref=tracks.sample(obj,t),tracks.rest(obj)
        if pose[4]>0: trees.append((tree,pose[:3],tracks.rotz(pose[3]-ref[3])*(ref[4]/pose[4])))
    best=None
    for tree,o,R in trees:
        a,b=(ear-o)@R,(src-o)@R
        dist=np.linalg.norm(b-a)
        if dist<.04: continue
        u=(b-a)/dist
        _,idx=tree.ray(a+.02*u,u,dist-.04)
        if idx<0: continue
        tri=tree.T[int(idx)]
        inv=np.linalg.inv(R)
        for i,j in ((0,1),(1,2),(2,0)):
            edge=tri[[i,j]]
            adjacent=np.flatnonzero((tree.T==edge[0]).any(1)&(tree.T==edge[1]).any(1))
            normals=tree.normal(adjacent)
            if len(adjacent)>1 and np.all(abs(normals@normals[0])>.9999): continue
            x,y=tree.V[edge]@inv+o
            v=y-x
            size=np.linalg.norm(v)
            if size<1e-8: continue
            v/=size
            p,q=(ear-x)@v,(src-x)@v
            da,db=np.linalg.norm(ear-x-p*v),np.linalg.norm(src-x-q*v)
            h=x+v*np.clip((db*p+da*q)/max(da+db,1e-10),0,size)
            length=np.linalg.norm(ear-h)+np.linalg.norm(src-h)
            if best is None or length<best[0]:
                if not blocks(space,ear,h,t) and not blocks(space,h,src,t): best=length,h
    return best


def echoes(space,e,listener):
    from .space import crosses
    ear=listener[0]
    p=np.asarray(e.get("pos",[0,0,0]),float)
    t=e["t"]
    direct=np.linalg.norm(ear-p)
    walls=[at(w,t) for w in space.walls]
    if getattr(space,"facets",None) is not None:
        from .rooms import reflections
        yield from reflections(space,ear,p,t,walls)
    if space.s["mesh_edges"] and blocks(space,ear,p,t):
        edge=mesh_edge(space,ear,p,t)
        if edge is not None:
            length,r=edge
            if length-direct<=171 and not any(crosses(ear,r,w) or crosses(r,p,w) for w in walls):
                yield r,length,1-space.s["transmission"],diffraction(max(0.,length-direct)),64
    if space.s["bounces"]==2:
        for a,b,r,q,length in double(ear,p,walls):
            if length-direct>171: continue
            if any(blocks(space,x,y,t) or any(crosses(x,y,w) for w in walls if w is not left and w is not right)
                   for x,y,left,right in ((ear,r,None,a),(r,q,a,b),(q,p,b,None))): continue
            g,i=absorption(tuple(a["absorption"]))
            h,j=absorption(tuple(b["absorption"]))
            yield r,length,a["reflection"]*b["reflection"],np.convolve(g,h),i+j
    for w in walls:
        def clear(a,b):
            return not any(crosses(a,b,v) for v in walls if v is not w) and not blocks(space,a,b,t)
        if crosses(ear,p,w):
            count=space.s.get("edge_paths",1)
            edge=around(ear,p,w,count)
            if edge is None: continue
            edges=[edge] if count==1 else edge
            for length,r,q in edges:
                if not (clear(ear,r) and clear(r,q) and clear(q,p)): continue
                extra=max(0.,length-direct)
                if extra>171: continue
                yield r,length,(1-w["transmission"])/len(edges),diffraction(extra),64
        elif w["reflection"]>0:
            for r,length in mirrors(ear,p,w):
                if length-direct<=171 and clear(ear,r) and clear(r,p):
                    yield r,length,w["reflection"],*absorption(tuple(w["absorption"]))
