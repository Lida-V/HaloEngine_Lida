"""MC23。線形に動く2三角形の内部が交わる時間帯。端の交差も追跡する。"""
from itertools import combinations
import numpy as np
from ..quality.cross import _pairs

# 交線長の制作基準とは別。境界に近い標本は非交差と断定しない。
SPACE = 1.e-11
TIME = 1.e-10
FOUR = np.array(list(combinations(range(6),4)))
KINDS = ("continuous","enter","leave","transient","reentry","uncertain")


def axes(p):
    """面の法線2本と辺同士の外積9本。"""
    a,b = p[:,:3],p[:,3:]
    u = a[:,[1,2,0]]-a
    v = b[:,[1,2,0]]-b
    n = np.concatenate((np.cross(u[:,:1],u[:,1:2]),np.cross(v[:,:1],v[:,1:2]),
                        np.cross(u[:,:,None],v[:,None]).reshape(-1,9,3)),axis=1)
    length = np.linalg.norm(n,axis=2,keepdims=True)
    return n/np.where(length>0,length,1.)


def margins(p,n):
    """各方向で相手と重なり始めるまでの余裕。負なら離れている。"""
    q = (p-p[:,:1])@n.transpose(0,2,1)
    a,b = q[:,:3],q[:,3:]
    return a.max(1)-b.min(1),b.max(1)-a.min(1)


def separated(x,y):
    # 中間姿勢から選んだ固定方向で、両端とも同じ側に分かれれば途中も分離。
    n = axes((x+y)*.5)
    a,b = margins(x,n)
    c,d = margins(y,n)
    return (np.minimum(np.maximum(a,c),np.maximum(b,d)) < -SPACE).any(1)


def state(p):
    """1=内部で交差、0=分離、-1=退化・接触境界など。"""
    n = axes(p)
    a,b = margins(p,n)
    valid = np.any(n!=0,axis=2)
    margin = np.where(valid,np.minimum(a,b),np.inf).min(1)
    proper = valid[:,:2].all(1)&(margin>SPACE)
    return np.where(margin < -SPACE,0,np.where(proper,1,-1))


def volumes(x,y):
    """6頂点から4点を選んだ15通り。符号付き体積の係数を低次から並べる。"""
    a,b,c,d = FOUR.T
    u,v,w = [x[:,i]-x[:,a] for i in (b,c,d)]
    du,dv,dw = [y[:,i]-y[:,a]-e for i,e in zip((b,c,d),(u,v,w))]
    n0 = np.cross(u,v)
    n1 = np.cross(u,dv)+np.cross(du,v)
    n2 = np.cross(du,dv)
    def dot(m,n):
        return np.einsum("ijk,ijk->ij",m,n)
    return np.stack([dot(n0,w),dot(n0,dw)+dot(n1,w),
                     dot(n1,dw)+dot(n2,w),dot(n2,dw)],axis=-1)


def cuts(coeff):
    """三次式の極値で単調区間に分け、符号が変わる根を二分する。"""
    p = coeff.reshape(-1,4)
    # Bernstein係数が同符号なら開区間に根はない。
    h,i,j,k = p.T
    controls = np.stack((h,h+i/3,h+(2*i+j)/3,h+i+j+k),axis=1)
    idx = np.flatnonzero((controls.min(1)<0)&(controls.max(1)>0))
    if not len(idx):
        return idx,np.empty(0)
    h,i,j,k = (p[idx]/np.abs(p[idx]).max(1,keepdims=True)).T
    disc = j*j-3*k*i
    q = -j-np.copysign(np.sqrt(np.maximum(disc,0)),j)
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        t1 = np.where((disc>=0)&(k!=0),q/(3*k),0.)
        t2 = np.where((disc>=0)&(q!=0),i/q,0.)
    times = np.sort(np.column_stack([np.zeros(len(idx)),t1,t2,np.ones(len(idx))]).clip(0,1),axis=1)
    def value(r,t):
        return ((k[r]*t+j[r])*t+i[r])*t+h[r]
    values = value(np.arange(len(idx))[:,None],times)
    r,s = np.nonzero((values[:,:-1]*values[:,1:]<0)&(np.diff(times)>0))
    lo,hi = times[r,s],times[r,s+1]
    negative = values[r,s]<0
    for _ in range(48):
        if not len(r):
            break
        mid = (lo+hi)*.5
        left = (value(r,mid)<0)==negative
        lo,hi = np.where(left,mid,lo),np.where(left,hi,mid)
    # 極値自体が根になる場合にも区切りを入れる。
    u,v = np.nonzero((times>0)&(times<1))
    return idx[np.r_[r,u]]//coeff.shape[1],np.r_[(lo+hi)*.5,times[u,v]]


def windows(x,y):
    """各組の開区間を、交差・分離・保留に分ける。孤立した接触は対象外。"""
    n = len(x)
    owner,t = cuts(volumes(x,y))
    owner = np.r_[np.arange(n),owner,np.arange(n)]
    t = np.r_[np.zeros(n),t,np.ones(n)]
    order = np.lexsort((t,owner))
    owner,t = owner[order],t[order]
    # 同時に複数の辺が当たると、同じ根でも丸めで別時刻になる。
    # 時間・移動距離とも分解能未満の場合だけまとめる。0,1 は動かさない。
    speed = np.linalg.norm(y-x,axis=2).max(1)
    tol = np.minimum(TIME,SPACE/np.maximum(speed,SPACE))
    starts = np.flatnonzero(np.r_[True,(np.diff(owner)!=0)|(np.diff(t)>tol[owner[1:]])])
    ends = np.r_[starts[1:]-1,len(t)-1]
    span = t[ends]-t[starts]
    merge = span<=tol[owner[starts]]
    take = np.repeat(~merge,ends-starts+1)
    take[starts] = True
    t[starts[merge]] = np.where(t[starts[merge]]==0,0,t[ends[merge]])
    owner,t = owner[take],t[take]
    pos = np.flatnonzero((np.diff(owner)==0)&(np.diff(t)>0))
    ids = owner[pos]
    lo,hi = t[pos],t[pos+1]
    mid = ((lo+hi)*.5)[:,None,None]
    label = state(x[ids]*(1-mid)+y[ids]*mid)
    label[hi-lo<TIME] = -1
    # 連続して同じ状態なら、無関係な辺の共面時刻をまとめる。
    starts = np.flatnonzero(np.r_[True,(np.diff(ids)!=0)|(np.diff(label)!=0)])
    ends = np.r_[starts[1:]-1,len(ids)-1]
    return ids[starts],lo[starts],hi[ends],label[starts]


def bounds(p,q):
    return np.minimum(p.min(1),q.min(1))-SPACE,np.maximum(p.max(1),q.max(1))+SPACE


def interval(a,b,old,new,existing):
    """表示面の全組が出発点。元の面番号で、離れてから再び交わる組を記録。"""
    x,y = (np.asarray(v,float) for v in old)
    u,v = (np.asarray(p,float) for p in new)
    if x.shape!=u.shape or y.shape!=v.shape or not all(np.isfinite(p).all() for p in (x,y,u,v)):
        raise ValueError("交差時間の検査には両端で同じ頂点数と有限な座標が必要です")
    # 両部品に共通の平行移動を取り除いて移動範囲を小さくする。
    shift = ((u-x).mean(0)+(v-y).mean(0))*.5
    x,y,u,v = x[a.tri],y[b.tri],(u-shift)[a.tri],(v-shift)[b.tri]
    i,j = _pairs(*bounds(x,u),*bounds(y,v),False)
    report = dict(total=len(x)*len(y),boxes=len(i),tested=0,existing=len(existing),
                  existing_by_kind=dict.fromkeys(KINDS,0),details=[],**dict.fromkeys(KINDS,0))
    for start in range(0,len(i),2048):
        m,n = i[start:start+2048],j[start:start+2048]
        p = np.concatenate([x[m],y[n]],axis=1)
        q = np.concatenate([u[m],v[n]],axis=1)
        keep = ~separated(p,q)
        if not keep.any():
            continue
        m,n,p,q = m[keep],n[keep],p[keep],q[keep]
        report["tested"] += len(p)
        ids,lo,hi,labels = windows(p,q)
        for first,last in zip(*_ranges(ids)):
            k = ids[first]
            states = labels[first:last]
            if len(states)==1 and states[0]==0:
                continue
            if -1 in states:
                kind = "uncertain"
            elif len(states)==1:
                kind = "continuous"
            elif np.count_nonzero(states==1)>1:
                kind = "reentry"
            elif states[0]==1:
                kind = "leave"
            elif states[-1]==1:
                kind = "enter"
            else:
                kind = "transient"
            report[kind] += 1
            pair = (int(a.faces[m[k]]),int(b.faces[n[k]]))
            if pair in existing:
                report["existing_by_kind"][kind] += 1
            if pair not in existing or kind in ("reentry","transient","uncertain"):
                report["details"].append(dict(triangles=pair,kind=kind,existing=pair in existing,
                    windows=[[float(lo[r]),float(hi[r]),int(labels[r])] for r in range(first,last)]))
    report["details"].sort(key=lambda row:row["triangles"])
    return report


def _ranges(ids):
    first = np.flatnonzero(np.r_[True,np.diff(ids)!=0])
    return first,np.r_[first[1:],len(ids)]
