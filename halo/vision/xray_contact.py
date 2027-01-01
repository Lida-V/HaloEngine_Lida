# Copyright (c) 2026 Lida
"""XR04。交線・面間隔・各視点の遮蔽を別々に調べる。"""
import numpy as np
from scipy.spatial import cKDTree
from ..quality.cross import crossing, _pairs, _boxes
from ..core.coords import m_to_mm
from .xray_view import project


def dot(a,b):
    return np.sum(a*b,axis=-1)


def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=b>0)


def distances(a,b):
    """非交差の三角形対。頂点と面、辺と辺の内部、辺端の順で候補を取る。"""
    best = np.full(len(a),np.inf)
    for x,y in ((a,b),(b,a)):
        n = np.cross(y[:,1]-y[:,0],y[:,2]-y[:,0])[:,None]
        e = np.roll(y,-1,axis=1)-y
        r = x[:,:,None]-y[:,None]
        inside = (dot(np.cross(e[:,None],r),n[:,None])>=0).all(2)
        h = div(dot(x-y[:,:1],n)**2,dot(n,n))
        best = np.minimum(best,np.where(inside&(dot(n,n)>0),h,np.inf).min(1))
        t = np.clip(div(dot(r,e[:,None]),dot(e,e)[:,None]),0,1)
        delta = r-t[...,None]*e[:,None]
        best = np.minimum(best,dot(delta,delta).min((1,2)))
    e = (np.roll(a,-1,axis=1)-a)[:,:,None]
    f = (np.roll(b,-1,axis=1)-b)[:,None]
    r = a[:,:,None]-b[:,None]
    n = np.cross(e,f)
    den = dot(n,n)
    s = div(dot(np.cross(f,r),n),den)
    t = div(dot(np.cross(e,r),n),den)
    ok = (den>0)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    return np.sqrt(np.minimum(best,np.where(ok,div(dot(n,r)**2,den),np.inf).min((1,2))))


def gap(a,b):
    v,t = a
    w,u = b
    upper = cKDTree(v[np.unique(t)]).query(w[np.unique(u)])[0].min()
    lo,hi = _boxes(v,t)
    l,h = _boxes(w,u)
    i,j = _pairs(lo-upper,hi+upper,l,h,False)
    for start in range(0,len(i),4096):
        s = slice(start,start+4096)
        upper = min(upper,distances(v[t[i[s]]],w[u[j[s]]]).min())
    return float(m_to_mm(upper))


def contact(scene,pair):
    a,b = (scene[n] for n in pair)
    raw = crossing(*a,*b)
    take = ~raw["flat"]
    keys = np.c_[raw["i"],raw["j"]][take]
    mm = 0. if len(raw["i"]) else gap(a,b)
    samples = np.array([.2,.5,.8])[:,None]
    points = raw["p0"][take,None]*(1-samples)+raw["p1"][take,None]*samples
    return dict(pair=list(pair),state="cross" if len(keys) else "touch" if mm<1e-6 else "gap",
                gap_mm=mm,faces=keys.tolist(),length_mm=m_to_mm(raw["length"][take].sum()),
                coplanar=int(raw["flat"].sum())),points


def exposure(scene,cam,record,points):
    if not len(points):
        return dict(visible=[],pixels=[])
    uv,_,scale,clip = project(points.reshape(-1,3),cam)
    _,_,w,h = cam
    inside = (scale>0)&(clip>=0)&(clip<=1)&(uv>=0).all(1)&(uv<[w,h]).all(1)
    if not inside.any():
        return dict(visible=[],pixels=[])
    v,p,_,_ = cam
    near = np.c_[uv[inside]/[w,h]*[2,-2]+[-1,1],np.zeros(inside.sum()),np.ones(inside.sum())]
    eye = near@np.linalg.inv(p@v).T
    eye = eye[:,:3]/eye[:,3:]
    ray = points.reshape(-1,3)[inside]-eye
    distance = np.linalg.norm(ray,axis=1)
    directions = ray/np.maximum(distance[:,None],1e-15)
    seen = distance>0
    # 各標本の位置で直接遮蔽を測る。画素中心への丸めで細い交線を消さない。
    for vertices,tri in scene.values():
        a,b,c = vertices[tri].transpose(1,0,2)
        e,f = b-a,c-a
        for i in np.flatnonzero(seen):
            r = eye[i]-a
            g = np.cross(directions[i],f)
            det = dot(e,g)
            den = np.where(abs(det)>1e-16,det,1)
            u = dot(r,g)/den
            q = np.cross(r,e)
            t = dot(q,directions[i])/den
            z = dot(q,f)/den
            if ((abs(det)>1e-16)&(u>=0)&(t>=0)&(u+t<=1)&(z>0)&(z<distance[i]-1e-5)).any():
                seen[i] = False
    keys = np.unique(np.flatnonzero(inside)[seen]//3)
    return dict(visible=[record["faces"][i] for i in keys],
                pixels=uv[inside][seen].astype(int).tolist())
